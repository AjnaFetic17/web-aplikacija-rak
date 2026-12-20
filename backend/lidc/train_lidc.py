"""
LIDC-IDRI UNet v1 (2026) — ispravke u odnosu na project/model:

  stari kod                                  ovdje
  ----------------------------------------   -----------------------------------------
  random_split po slice-u (simulacija:       split po PACIJENTU (train/val/test),
  96.8% val slice-ova ima nodulu u treningu) stratifikovan, sacuvan u split.json
  malignancy 3 ("neodredjeno") = rak           1-2 = benigno, 4-5 = maligno, 3 = ignorisi
  resize svakog isjecka na 128 (rasteze,       isjecak se NE skalira: centriran na
  gubi velicinu nodule)                        platno 192x192 (velicina ostaje stvarna)
  1 slice                                      2.5D: slice-1, slice, slice+1 kao 3 kanala
  UNet od nule, 2 epohe, sigmoid+BCE           ResNet34-UNet (ImageNet), logiti, bf16, cosine
  klasifikacija iz bottleneck-a               maskom vodjen pooling (cls_pool="mask")
  Dice prosjek po batchu, prag 0.5            globalni Dice, pragovi birani na validaciji,
                                              ocjena po noduli, bootstrap CI po pacijentu
  nodula uvijek tacno u centru                slucajni pomak +-24 px pri treningu

Upotreba:
  python -B train_lidc.py train --out runs/lidc_v1
  python -B train_lidc.py eval  --out runs/lidc_v1
"""
import sys, json, math, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
PT2 = Path(__file__).resolve().parents[1] / "cbis"
sys.path.insert(0, str(PT2))
from unet import ResNetUNet          # noqa: E402
from losses import SegClsLoss        # noqa: E402

ROOT = Path(r"D:\Ajna\LIDC-IDRI-2025")
CANVAS = 192
HU_MIN, HU_MAX = -1200.0, 600.0


# ---------------------------------------------------------------- podaci
def load_nodules(root=ROOT):
    """Vraca listu nodula: dict(pid, nod, mal, slices={slice_no: (img_hu, mask)})."""
    meta = pd.read_csv(root / "meta_info.csv")
    meta = meta[~meta.is_clean]
    out = []
    for (pid, nod), g in meta.groupby(["patient_id", "nodule_no"]):
        f = f"LIDC-IDRI-{pid:04d}"
        sl = {}
        for r in g.itertuples():
            im = np.load(root / "IMAGE" / f / f"{r.original_image}.npy").astype(np.float32)
            mk = np.load(root / "MASK" / f / f"{r.mask_image}.npy") > 0
            sl[int(r.slice_no)] = (im, mk)
        out.append({"pid": int(pid), "nod": int(nod), "mal": int(g.malignancy.iloc[0]), "slices": sl})
    return out


def label_of(mal):
    return 1.0 if mal >= 4 else (0.0 if mal <= 2 else -1.0)


def make_split(nodules, seed=42, frac=(0.70, 0.15, 0.15)):
    """Split po pacijentu, stratifikovan po najvecoj malignosti pacijenta."""
    pm = {}
    for n in nodules:
        pm[n["pid"]] = max(pm.get(n["pid"], 0), n["mal"])
    rng = np.random.default_rng(seed)
    split = {"train": [], "val": [], "test": []}
    for m in sorted(set(pm.values())):
        ps = sorted(p for p, v in pm.items() if v == m)
        rng.shuffle(ps)
        a = int(round(len(ps) * frac[0])); b = a + int(round(len(ps) * frac[1]))
        split["train"] += ps[:a]; split["val"] += ps[a:b]; split["test"] += ps[b:]
    return {k: sorted(int(x) for x in v) for k, v in split.items()}


def window(a):
    return np.clip((a - HU_MIN) / (HU_MAX - HU_MIN), 0, 1).astype(np.float32)


PNG = False      # --png: ulaz u domeni PRIKAZANE slike (kao PNG presjek); default ponasanje nepromijenjeno


def stack25(slices, s, channels, rng=None):
    im, mk = slices[s]
    if PNG:          # 03.10.2026: model za PNG presjek (train_lidc_png.png_like: nasumican prozor/8 bita/JPEG u treningu)
        import train_lidc_png as PNGM
        return PNGM.png_like(im, rng)[None], mk
    if channels == 1:
        return window(im)[None], mk
    nb = [slices.get(s + d, slices[s])[0] for d in (-1, 0, 1)]
    return np.stack([window(x) for x in nb]), mk


def place(x, m, dy=0, dx=0, size=CANVAS):
    """Isjecak na platno size x size, centriran + pomak. Vraca i box za vracanje nazad."""
    c, h, w = x.shape
    X = np.zeros((c, size, size), np.float32)          # 0 = HU_MIN (zrak/van pluca)
    M = np.zeros((size, size), np.float32)
    y0 = (size - h) // 2 + dy; x0 = (size - w) // 2 + dx
    # odsijeci ako izlazi van platna (isjecci su do 162 px pa rijetko)
    sy0, sx0 = max(0, -y0), max(0, -x0)
    ty0, tx0 = max(0, y0), max(0, x0)
    hh = min(h - sy0, size - ty0); ww = min(w - sx0, size - tx0)
    X[:, ty0:ty0 + hh, tx0:tx0 + ww] = x[:, sy0:sy0 + hh, sx0:sx0 + ww]
    M[ty0:ty0 + hh, tx0:tx0 + ww] = m[sy0:sy0 + hh, sx0:sx0 + ww]
    return X, M, (ty0, tx0, hh, ww, sy0, sx0)


class SliceSet(torch.utils.data.Dataset):
    def __init__(self, nodules, channels=3, train=False, shift=24):
        self.items = [(i, s) for i, n in enumerate(nodules) for s in sorted(n["slices"])]
        self.nod, self.ch, self.train, self.shift = nodules, channels, train, shift

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        i, s = self.items[k]
        n = self.nod[i]
        x, m = stack25(n["slices"], s, self.ch, np.random.default_rng() if (self.train and PNG) else None)
        if self.train:
            dy, dx = np.random.randint(-self.shift, self.shift + 1, 2)
        else:
            dy = dx = 0
        X, M, _ = place(x, m, dy, dx)
        if self.train:
            if np.random.rand() < 0.5: X, M = X[:, :, ::-1], M[:, ::-1]
            if np.random.rand() < 0.5: X, M = X[:, ::-1], M[::-1]
            r = np.random.randint(4); X, M = np.rot90(X, r, (1, 2)), np.rot90(M, r)
            X = X * np.random.uniform(0.9, 1.1) + np.random.uniform(-0.05, 0.05)
            X = np.clip(X, 0, 1)
        return (torch.from_numpy(np.ascontiguousarray(X)),
                torch.from_numpy(np.ascontiguousarray(M))[None],
                torch.tensor(label_of(n["mal"])))


# ---------------------------------------------------------------- trening
def build(channels):
    return ResNetUNet(in_channels=channels, cls_pool="mask", pretrained=True, dropout=0.5)


def train(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    if dev.type == "cpu":
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    t0 = time.time()
    nods = load_nodules()
    if a.limit:
        nods = nods[:a.limit]
    split = make_split(nods, a.seed)
    (out / "split.json").write_text(json.dumps(split))
    part = {k: [n for n in nods if n["pid"] in set(v)] for k, v in split.items()}
    for k, v in part.items():
        lab = [label_of(n["mal"]) for n in v]
        print(f"[SPLIT] {k}: pacijenata {len(split[k])}, nodula {len(v)}, slice-ova "
              f"{sum(len(n['slices']) for n in v)}, benigno {lab.count(0.0)}, maligno {lab.count(1.0)}, "
              f"neodredjeno {lab.count(-1.0)}")
    print(f"[DATA] ucitano za {time.time() - t0:.0f}s"); sys.stdout.flush()

    tr = SliceSet(part["train"], a.channels, train=True)
    va = SliceSet(part["val"], a.channels)
    dl = torch.utils.data.DataLoader(tr, a.batch_size, shuffle=True, num_workers=0, drop_last=True)
    ytr = np.array([label_of(part["train"][i]["mal"]) for i, _ in tr.items])
    posw = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))
    model = build(a.channels).to(dev)
    crit = SegClsLoss(pos_weight=posw).to(dev)
    enc = list(model.encoder_parameters()); encid = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in encid]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr * 0.1}, {"params": rest, "lr": a.lr}],
                            weight_decay=1e-4)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / steps))))
    best, bad = -1, 0
    for ep in range(1, a.epochs + 1):
        model.train(); tl = 0; t1 = time.time()
        for X, M, y in dl:
            X, M, y = X.to(dev), M.to(dev), y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                s, c = model(X)
            loss, _, _ = crit(s.float(), M, c.float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tl += loss.item()
        r = evaluate(model, part["val"], a.channels, dev, tta=False)
        score = r["dice_global"] + (r["auc_nodule"] or 0)
        mark = ""
        if score > best:
            best, bad = score, 0; mark = " *"
            torch.save({"model": model.state_dict(), "channels": a.channels, "epoch": ep,
                        "val": r, "split": split, "canvas": CANVAS, "png": PNG}, out / "best.pth")
        else:
            bad += 1
        print(f"ep {ep:3d} loss {tl / len(dl):.4f} | val Dice {r['dice_global']:.4f} "
              f"AUC nodula {r['auc_nodule']:.4f} promasaj {r['miss_nodule']:.3f} "
              f"| {time.time() - t1:.0f}s{mark}"); sys.stdout.flush()
        if bad >= a.early_stop:
            print("EARLY STOP"); break
    print("TRENING GOTOV, best score", round(best, 4))


# ---------------------------------------------------------------- evaluacija
@torch.no_grad()
def predict(model, nodules, channels, dev, tta=True, bs=64):
    """Po slice-u: vjerovatnoca maske vracena na originalni isjecak + cls logit."""
    model.eval()
    ds = SliceSet(nodules, channels)
    probs, logits = [], []
    flips = [(), (2,), (3,), (2, 3)] if tta else [()]
    for i in range(0, len(ds), bs):
        idx = range(i, min(len(ds), i + bs))
        batch = [ds[k] for k in idx]
        X = torch.stack([b[0] for b in batch]).to(dev)
        ps, cs = 0, 0
        for f in flips:
            xi = X.flip(f) if f else X
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                s, c = model(xi)
            s = torch.sigmoid(s.float())
            ps = ps + (s.flip(f) if f else s); cs = cs + c.float()
        ps = (ps / len(flips))[:, 0].cpu().numpy(); cs = (cs / len(flips)).cpu().numpy()
        for k, p, c in zip(idx, ps, cs):
            n_i, s_no = ds.items[k]
            im, mk = nodules[n_i]["slices"][s_no]
            _, _, (ty, tx, hh, ww, sy, sx) = place(im[None], mk)
            full = np.zeros(mk.shape, np.float32)
            full[sy:sy + hh, sx:sx + ww] = p[ty:ty + hh, tx:tx + ww]
            probs.append(full); logits.append(float(c))
    return ds.items, probs, logits


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def summarize(nodules, items, probs, logits, thr=0.5):
    inter = tot = 0
    per_nod = {}
    for (i, s), p, c in zip(items, probs, logits):
        mk = nodules[i]["slices"][s][1]; b = p > thr
        ii, tt = (b & mk).sum(), b.sum() + mk.sum()
        inter += ii; tot += tt
        d = per_nod.setdefault(i, [0, 0, []]); d[0] += ii; d[1] += tt; d[2].append(c)
    nd = {i: 2 * v[0] / max(1, v[1]) for i, v in per_nod.items()}
    y = np.array([label_of(nodules[i]["mal"]) for i in per_nod])
    sc = np.array([np.mean(v[2]) for v in per_nod.values()])
    v = y >= 0
    return {"dice_global": float(2 * inter / max(1, tot)),
            "dice_nodule_mean": float(np.mean(list(nd.values()))),
            "miss_nodule": float(np.mean([x < 0.01 for x in nd.values()])),
            "auc_nodule": auc(y[v], sc[v]), "_y": y, "_score": sc, "_ndice": nd}


def evaluate(model, nodules, channels, dev, tta=True, thr=0.5):
    items, probs, logits = predict(model, nodules, channels, dev, tta)
    r = summarize(nodules, items, probs, logits, thr)
    return {k: v for k, v in r.items() if not k.startswith("_")}


def center_baseline(hu, thr=-500):
    from scipy import ndimage
    lab, n = ndimage.label(hu > thr)
    if n == 0:
        return np.zeros(hu.shape, bool)
    cy, cx = np.array(hu.shape) // 2
    if lab[cy, cx]:
        return lab == lab[cy, cx]
    yy, xx = np.nonzero(lab)
    k = np.argmin((yy - cy) ** 2 + (xx - cx) ** 2)
    return lab == lab[yy[k], xx[k]]


THR = np.round(np.arange(0.30, 0.81, 0.05), 2)


def nodule_records(nodules, items, probs, logits, baseline=False):
    """Po noduli: pacijent, labela, prosjecni logit, [TP, FP, FN] po pragu (piksela na originalnom
    isjecku, zbir preko slice-ova) i isto za trivijalnu referencu. Sve metrike i bootstrap se
    racunaju iz ovih zapisa, pa se mogu ponoviti na CPU-u iz per_nodule_<split>.json."""
    rec = {}
    for (i, s), p, c in zip(items, probs, logits):
        im, mk = nodules[i]["slices"][s]
        r = rec.setdefault(i, {"patient": nodules[i]["pid"], "nodule": nodules[i]["nod"],
                               "malignancy": nodules[i]["mal"], "y": label_of(nodules[i]["mal"]),
                               "_lg": [], "S": np.zeros((len(THR), 3), np.int64), "B": np.zeros(3, np.int64)})
        r["_lg"].append(c)
        for k, t in enumerate(THR):
            bb = p > t
            r["S"][k] += [(bb & mk).sum(), (bb & ~mk).sum(), (~bb & mk).sum()]
        if baseline:
            bl = center_baseline(im)
            r["B"] += [(bl & mk).sum(), (bl & ~mk).sum(), (~bl & mk).sum()]
    out = []
    for r in rec.values():
        r["logit"] = float(np.mean(r.pop("_lg"))); out.append(r)
    return out


def cluster_boot(recs, fn, n=10000, seed=0):
    """Klaster bootstrap po PACIJENTU. fn(lista zapisa) -> dict brojeva; vraca 95% CI i P(>0)."""
    rng = np.random.default_rng(seed)
    pats = sorted({r["patient"] for r in recs})
    by = {p: [r for r in recs if r["patient"] == p] for p in pats}
    acc = {}
    for _ in range(n):
        smp = [r for j in rng.integers(0, len(pats), len(pats)) for r in by[pats[j]]]
        for k, v in fn(smp).items():
            if v is not None and np.isfinite(v):
                acc.setdefault(k, []).append(v)
    return {k: {"ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                "p_gt0": float(np.mean(np.array(v) > 0))} for k, v in acc.items()}


def seg_stats(recs, k):
    S = np.array([r["S"][k] for r in recs], float); B = np.array([r["B"] for r in recs], float)
    nd = 2 * S[:, 0] / np.maximum(1, 2 * S[:, 0] + S[:, 1] + S[:, 2])
    bd = 2 * B[:, 0] / np.maximum(1, 2 * B[:, 0] + B[:, 1] + B[:, 2])
    g = 2 * S[:, 0].sum() / max(1, (2 * S[:, 0] + S[:, 1] + S[:, 2]).sum())
    gb = 2 * B[:, 0].sum() / max(1, (2 * B[:, 0] + B[:, 1] + B[:, 2]).sum())
    return {"dice_global": g, "dice_nodule_mean": float(nd.mean()), "miss_rate": float((nd < 0.01).mean()),
            "baseline_dice_global": gb, "baseline_dice_nodule_mean": float(bd.mean()),
            "diff_global_model_minus_baseline": g - gb,
            "diff_nodule_mean_model_minus_baseline": float(nd.mean() - bd.mean())}


def cls_stats(recs, t_bal=None, t_s90=None):
    r = [x for x in recs if x["y"] >= 0]
    y = np.array([x["y"] for x in r]); sc = np.array([x["logit"] for x in r])
    out = {"auc": auc(y, sc) if 0 < y.sum() < len(y) else None}
    for nm, t in (("bal", t_bal), ("s90", t_s90)):
        if t is not None and len(y):
            pr = sc >= t
            out[f"sens_{nm}"] = float((pr & (y == 1)).sum() / max(1, (y == 1).sum()))
            out[f"spec_{nm}"] = float((~pr & (y == 0)).sum() / max(1, (y == 0).sum()))
    return out


def run_eval(a):
    """Test po pacijentu; pragovi (segmentacija i klasifikacija) SAMO sa validacije;
    klaster bootstrap 10000 po pacijentu; per_nodule_<split>.json za ponavljanje na CPU-u."""
    from scipy.stats import mannwhitneyu
    from sklearn.metrics import roc_curve
    out = Path(a.out); dev = torch.device(a.device)
    if dev.type == "cpu":
        torch.set_num_threads(a.threads)
    ck = torch.load(out / "best.pth", map_location="cpu", weights_only=False)
    global PNG
    PNG = bool(ck.get("png", PNG))                  # PNG model se uvijek ocjenjuje u PNG domeni
    model = build(ck["channels"]); model.load_state_dict(ck["model"]); model.to(dev)
    nods = load_nodules(); split = ck["split"]
    part = {k: [n for n in nods if n["pid"] in set(v)] for k, v in split.items()}
    leak = {"train&val": len(set(split["train"]) & set(split["val"])),
            "train&test": len(set(split["train"]) & set(split["test"])),
            "val&test": len(set(split["val"]) & set(split["test"]))}
    rv = nodule_records(part["val"], *predict(model, part["val"], ck["channels"], dev))
    rt = nodule_records(part["test"], *predict(model, part["test"], ck["channels"], dev), baseline=True)
    kv = int(np.argmax([seg_stats(rv, k)["dice_global"] for k in range(len(THR))]))
    yv = np.array([x["y"] for x in rv if x["y"] >= 0]); sv = np.array([x["logit"] for x in rv if x["y"] >= 0])
    fpr, tpr, th = roc_curve(yv, sv)
    t_bal = float(th[np.argmax(tpr - fpr)]); t_s90 = float(th[np.argmax(tpr >= 0.90)])
    seg = seg_stats(rt, kv); cls = cls_stats(rt, t_bal, t_s90)
    ci = cluster_boot(rt, lambda R: {**seg_stats(R, kv), **cls_stats(R, t_bal, t_s90)})
    yt = np.array([x["y"] for x in rt if x["y"] >= 0]); st = np.array([x["logit"] for x in rt if x["y"] >= 0])
    mw = mannwhitneyu(st[yt == 1], st[yt == 0], alternative="greater")
    res = {"epoch": ck["epoch"], "channels": ck["channels"], "bootstrap": "10000, klaster = pacijent",
           "leakage_patients": leak,
           "test_patients": len(split["test"]), "test_nodules": len(rt), "test_slices": int(sum(len(n["slices"]) for n in part["test"])),
           "test_nodules_clear(1-2 vs 4-5)": int(len(yt)), "test_malignant": int(yt.sum()),
           "seg_threshold(val)": float(THR[kv]), "cls_thr_balanced(val Youden)": t_bal, "cls_thr_sens90(val)": t_s90,
           "test_seg": seg, "test_cls": cls, "ci95": ci,
           "mann_whitney_u": float(mw.statistic), "mann_whitney_p(one-sided, maligno > benigno)": float(mw.pvalue),
           "val_seg": seg_stats(rv, kv), "val_cls": cls_stats(rv)}
    print(json.dumps(res, indent=1, default=float))
    (out / "eval.json").write_text(json.dumps(res, indent=1, default=float))
    ser = lambda R: [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in R]
    (out / "per_nodule_test.json").write_text(json.dumps({"thr": THR.tolist(), "seg_thr_index(val)": kv,
        "fields": {"S": "[TP,FP,FN] po pragu", "B": "[TP,FP,FN] trivijalna referenca", "logit": "prosjek po slice-ovima",
                   "y": "1 = malignost 4-5, 0 = 1-2, -1 = 3 (iskljuceno)"}, "records": ser(rt)}))
    (out / "per_nodule_val.json").write_text(json.dumps({"thr": THR.tolist(), "records": ser(rv)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--out", default="runs/lidc_v1")
    ap.add_argument("--channels", type=int, default=3, choices=[1, 3])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--early-stop", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda", help="cpu kad GPU trenira nesto drugo")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="samo za brzi test: broj nodula")
    ap.add_argument("--png", action="store_true", help="PNG domena (samo 1 kanal); za /api/pluca-presjek")
    a = ap.parse_args()
    if a.png:
        assert a.channels == 1, "--png radi sa --channels 1"
        PNG = True
    train(a) if a.cmd == "train" else run_eval(a)
