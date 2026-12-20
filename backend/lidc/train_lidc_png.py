"""
PNG nacin za pluca (vlasnica 03.10.2026: "nacin sa png jako vazan"): jedan presjek CT-a kao slika.

PNG nema HU (vec je "obojen" nekim prozorom), nema velicinu piksela i nema susjedne presjeke.
2.5D detektor u nacinu jednog presjeka (HU, bez PNG-a) na testu: CPM 0.370 (3 presjeka 0.570).
Ovdje sve radi u domeni PRIKAZANE slike (0..1 iz 8-bitnog PNG-a):
  - DICOM presjek -> standardni plucni prozor (W 1500, L -600) -> 8 bita, isto kao PNG
  - trening simulira PNG: nasumicni prozor, 8 bita, gamma, JPEG, velicina +-25 %

  det    dotreniravanje 2.5D detektora (det_v1/final.pth), uvijek jedan presjek, PNG simulacija
  cands  kandidati detektora na train/val/test presjecima (za fazu 2 i evaluaciju)
  fpr    2D faza 2: ResNet34 (ImageNet) na isjecku 96x96 oko kandidata -> nodula / nije
  eval   evaluacija PO PRESJEKU (to je ono sto web dobije): skup presjeka = centralni presjek svake
         LUNA16 nodule + 10 nasumicnih presjeka bez nodule po skenu; FROC po presjeku
         (osjetljivost vs lazni nalazi po presjeku), radne tacke sa val, klaster bootstrap 10000
         po pacijentu; standardni prozor + robusnost (drugi prozori, JPEG)

  python -B train_lidc_png.py det   --out runs/png_det
  python -B train_lidc_png.py cands --out runs/png_det
  python -B train_lidc_png.py fpr   --out runs/png_det
  python -B train_lidc_png.py eval  --out runs/png_det
"""
import sys, json, math, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
import train_lidc_det as D     # noqa: E402

STD_WIN = (1500.0, -600.0)                                             # (sirina, centar) standardni plucni
WINDOWS = [(1500, -600), (1600, -550), (2000, -500), (1200, -700), (1400, -500), (1800, -450), (1000, -650)]
EVAL_VARIANTS = {"std": dict(win=STD_WIN, jpeg=None), "w2000": dict(win=(2000, -500), jpeg=None),
                 "w1200": dict(win=(1200, -700), jpeg=None), "jpeg75": dict(win=STD_WIN, jpeg=75)}
RATES = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)                               # lazni nalazi po PRESJEKU
FPR_PATCH = 96


# ---------------------------------------------------------------- PNG domena
def display(hu, win=STD_WIN):
    W, L = win
    return np.clip((np.asarray(hu, np.float32) - (L - W / 2)) / W, 0, 1)


def png_like(hu, rng=None, win=STD_WIN, jpeg=None):
    """HU presjek/isjecak -> slika kakvu bi dao PNG (0..1, 8 bita). rng != None: nasumicna simulacija."""
    if rng is not None:
        win = WINDOWS[rng.integers(len(WINDOWS))]
        win = (win[0] * rng.uniform(0.9, 1.1), win[1] + rng.uniform(-50, 50))
    x = np.round(display(hu, win) * 255).astype(np.uint8)
    if rng is not None and rng.random() < 0.3:
        x = np.clip(255 * (x / 255.0) ** rng.uniform(0.8, 1.25), 0, 255).astype(np.uint8)
    q = jpeg if rng is None else (int(rng.integers(60, 96)) if rng.random() < 0.3 else None)
    if q:
        x = cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_GRAYSCALE)
    return x.astype(np.float32) / 255.0


def as3(x):
    return np.repeat(np.asarray(x, np.float32)[None], 3, 0)


def image_from_upload(arr):
    """Ucitana slika (PNG/JPG, 8 ili 16 bita, siva ili RGB) -> (512x512 0..1, faktor skaliranja)."""
    a = np.asarray(arr)
    if a.ndim == 3:
        a = cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2GRAY)
    a = a.astype(np.float32); a = a / (65535.0 if a.max() > 255 else 255.0)
    f = 512.0 / max(a.shape)
    if abs(f - 1) > 1e-3:
        a = cv2.resize(a, (int(round(a.shape[1] * f)), int(round(a.shape[0] * f))), interpolation=cv2.INTER_AREA)
    out = np.zeros((512, 512), np.float32); out[:a.shape[0], :a.shape[1]] = a
    return out, f


# ---------------------------------------------------------------- trening detektora
class PngPatchSet(torch.utils.data.Dataset):
    def __init__(self, scans, nods, n, patch=256, p_pos=0.5, seed=0):
        self.scans = list(scans); self.n, self.patch, self.p_pos, self.seed = n, patch, p_pos, seed
        nd = nods[nods.scan.isin(self.scans) & (nods.consensus_voxels > 0)]
        self.pos = nd[["scan", "z0", "z1", "cy", "cx"]].values.tolist()
        t = pd.read_csv(D.DATA / "scans.csv"); self.depth = dict(zip(t.scan, t.z))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed * 1_000_003 + i + int(time.time() * 1e3) % 100000)
        P, half = self.patch, self.patch // 2
        if rng.random() < self.p_pos and self.pos:
            s, z0, z1, cy, cx = self.pos[rng.integers(len(self.pos))]; z = int(rng.integers(z0, z1))
        else:
            s = self.scans[rng.integers(len(self.scans))]; z = int(rng.integers(0, self.depth[s])); cy = cx = None
        vol = np.load(D.DATA / "vol" / f"{s}.npy", mmap_mode="r"); msk = np.load(D.DATA / "mask" / f"{s}.npy", mmap_mode="r")
        hu, m = np.asarray(vol[z], np.float32), (np.asarray(msk[z]) > 0).astype(np.uint8)
        f = rng.uniform(0.75, 1.3)                                    # nepoznata velicina piksela u PNG-u
        S = int(round(512 * f))
        hu = cv2.resize(hu, (S, S), interpolation=cv2.INTER_LINEAR); m = cv2.resize(m, (S, S), interpolation=cv2.INTER_NEAREST)
        if S < P:
            hu = np.pad(hu, ((0, P - S), (0, P - S)), constant_values=-1024); m = np.pad(m, ((0, P - S), (0, P - S))); S = P
        if cy is None:
            cy, cx = rng.integers(half, S - half + 1, 2)
        else:
            cy, cx = int(cy * f + rng.integers(-half + 24, half - 24)), int(cx * f + rng.integers(-half + 24, half - 24))
        cy, cx = min(max(cy, half), S - half), min(max(cx, half), S - half)
        x = png_like(hu[cy - half:cy + half, cx - half:cx + half], rng); mm = m[cy - half:cy + half, cx - half:cx + half].astype(np.float32)
        if rng.random() < 0.5: x, mm = x[:, ::-1], mm[:, ::-1]
        if rng.random() < 0.5: x, mm = x[::-1], mm[::-1]
        r = int(rng.integers(4)); x, mm = np.rot90(x, r), np.rot90(mm, r)
        return torch.from_numpy(as3(np.ascontiguousarray(x))), torch.from_numpy(np.ascontiguousarray(mm))[None]


@torch.no_grad()
def predict_slices(model, imgs, dev, bs=8):
    """imgs: lista 512x512 (0..1) -> logit mape (float32). Skor = logit (sigmoid se saturira)."""
    out = []
    for i in range(0, len(imgs), bs):
        X = torch.from_numpy(np.stack([as3(x) for x in imgs[i:i + bs]])).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            s, _ = model(X)
        out += list(s.float()[:, 0].cpu().numpy())
    return out


def cands2d(logit, lo=0.2, min_px=3):
    """2D komponente sigmoid > lo (8-susjedstvo), skor = max logit, spajanje fragmenata kao u 3D."""
    from scipy import ndimage
    prob = 1.0 / (1.0 + np.exp(-logit))
    lab, n = ndimage.label(prob > lo, structure=np.ones((3, 3)))
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    mx = ndimage.maximum(logit, lab, idx); cnt = ndimage.sum(np.ones_like(lab, np.uint8), lab, idx)
    com = ndimage.center_of_mass(prob, lab, idx); boxes = ndimage.find_objects(lab)
    kept = []
    for i in np.argsort(-cnt):
        c = com[i]
        if not any(all(boxes[k][d].start - 2 <= c[d] < boxes[k][d].stop + 2 for d in range(2)) for k in kept):
            kept.append(i)
    return [(float(mx[i]), float(com[i][0]), float(com[i][1]), int(cnt[i])) for i in kept if cnt[i] >= min_px]


def train_det(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); dev = torch.device(a.device); torch.manual_seed(a.seed)
    scans, nods = D.load_tables()
    split = json.loads((Path(a.init).parent / "split.json").read_text()); (out / "split.json").write_text(json.dumps(split))
    vset = slice_set(split["val"], nods, n_neg=4, seed=1)
    model = D.build(); model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"]); model.to(dev)
    print(f"[INIT] {a.init}; val presjeka {len(vset)} (sa nodulom {sum(1 for v in vset if v['targets'])})"); sys.stdout.flush()
    ds = PngPatchSet(split["train"], nods, a.patches, 256, 0.5, a.seed)
    dl = torch.utils.data.DataLoader(ds, a.batch_size, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    enc = list(model.encoder_parameters()); encid = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in encid]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr * 0.1}, {"params": rest, "lr": a.lr}], weight_decay=1e-4)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / steps))))
    best, bad = -1.0, 0
    for ep in range(1, a.epochs + 1):
        ds.seed = a.seed * 1000 + ep; model.train(); tl = 0; t1 = time.time()
        for X, M in dl:
            X, M = X.to(dev, non_blocking=True), M.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                s, _ = model(X)
            loss = D.seg_loss(s.float(), M)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        model.eval()
        r = froc_slice(det_records(model, vset, dev, "std"))
        mark = ""
        if r["cpm"] > best:
            best, bad, mark = r["cpm"], 0, " *"
            torch.save({"model": model.state_dict(), "epoch": ep, "val": r}, out / "det_best.pth")
        else:
            bad += 1
        print(f"ep {ep:3d} loss {tl / len(dl):.4f} | val CPM/presjek {r['cpm']:.4f} sens@0.1 {r[0.1]:.3f} @0.5 {r[0.5]:.3f} "
              f"max {r['max_sens']:.3f} | {time.time() - t1:.0f}s{mark}"); sys.stdout.flush()
        torch.save({"model": model.state_dict(), "epoch": ep}, out / "det_last.pth")
        if bad >= a.early_stop:
            print("EARLY STOP"); break
    print("PNG DET GOTOV, best val CPM/presjek", round(best, 4))


# ---------------------------------------------------------------- skup presjeka i FROC po presjeku
def slice_set(names, nods, n_neg=10, seed=0):
    """Centralni presjek svake LUNA16 nodule (ciljevi = LUNA16 nodule koje presijecaju taj presjek,
    ostale nodule na presjeku = irelevantne) + n_neg nasumicnih presjeka bez ikakve nodule (+-2)."""
    rng = np.random.default_rng(seed); t = pd.read_csv(D.DATA / "scans.csv").set_index("scan")
    nd = nods[nods.consensus_voxels > 0]; out = []
    for s in names:
        ns = nd[nd.scan == s]; Z = int(t.loc[s, "z"]); ps = float(t.loc[s, "pixel_spacing"])
        seen = set()
        for r in ns[ns.luna16 == 1].itertuples():
            z = int(round(r.cz))
            if z in seen:
                continue
            seen.add(z)
            on = ns[(ns.z0 <= z) & (ns.z1 > z)]
            out.append({"scan": s, "z": z, "ps": ps, "targets": on[on.luna16 == 1][["nodule", "cy", "cx", "diameter_mm"]].values.tolist(),
                        "ignore": on[on.luna16 != 1][["nodule", "cy", "cx", "diameter_mm"]].values.tolist()})
        busy = np.zeros(Z, bool)
        for r in ns.itertuples():
            busy[max(0, int(r.z0) - 2):min(Z, int(r.z1) + 2)] = True
        free = np.nonzero(~busy)[0]
        for z in rng.choice(free, min(n_neg, len(free)), replace=False) if len(free) else []:
            out.append({"scan": s, "z": int(z), "ps": ps, "targets": [], "ignore": []})
    return out


def load_slice(v, variant="std"):
    vol = np.load(D.DATA / "vol" / f"{v['scan']}.npy", mmap_mode="r")
    if variant == "hu":                     # referenca: HU kao u treningu det_v1 (bez PNG-a), jedan presjek
        return D.window(np.asarray(vol[v["z"]], np.float32))
    e = EVAL_VARIANTS[variant]
    return png_like(np.asarray(vol[v["z"]], np.float32), None, e["win"], e["jpeg"])


def match2d(cs, v):
    """Kandidat pogadja nodulu ako mu je centar unutar max(d/2, 1.5 mm) od centra nodule (u ravni presjeka)."""
    out = []
    for sc, y, x, n in cs:
        kind, nid = "fp", -1
        for lst, lab in ((v["targets"], "tp"), (v["ignore"], "ign")):
            for nod, cy, cx, d in lst:
                if math.hypot((cy - y) * v["ps"], (cx - x) * v["ps"]) <= max(d / 2, 1.5):
                    kind, nid = lab, int(nod); break
            if kind != "fp":
                break
        out.append((sc, kind, nid))
    return out


def det_records(model, vset, dev, variant="std", keep=False):
    recs = []
    for i in range(0, len(vset), 32):
        chunk = vset[i:i + 32]; imgs = [load_slice(v, variant) for v in chunk]
        for v, lg, img in zip(chunk, predict_slices(model, imgs, dev), imgs):
            cs = cands2d(lg)
            r = {"scan": v["scan"], "z": v["z"], "n_t": len(v["targets"]), "m": match2d(cs, v)}
            if keep:
                r["cands"] = cs
            recs.append(r)
    return recs


def froc_slice(recs):
    """recs: lista {n_t, m=[(skor, vrsta, id)]}; osjetljivost nad ciljnim nodulama vs FP po PRESJEKU."""
    best, fps, tot = {}, [], 0
    for i, r in enumerate(recs):
        tot += r["n_t"]
        for sc, k, nid in r["m"]:
            if k == "tp":
                best[(i, nid)] = max(best.get((i, nid), -np.inf), sc)
            elif k == "fp":
                fps.append(sc)
    fps = np.sort(fps)[::-1]; tp = np.array(sorted(best.values(), reverse=True)); n = len(recs)
    res = {}
    for rt in RATES:
        k = int(rt * n); thr = fps[k] if k < len(fps) else -np.inf
        res[rt] = float((tp > thr).sum() / max(1, tot))
    res["cpm"] = float(np.mean([res[r] for r in RATES])); res["max_sens"] = len(best) / max(1, tot)
    res["n_slices"], res["n_targets"] = n, tot
    return res


def op_thr(recs, rate):
    fps = np.sort([sc for r in recs for sc, k, _ in r["m"] if k == "fp"])[::-1]
    k = int(rate * len(recs)); return float(fps[k]) if k < len(fps) else -1e9


def at_thr(recs, thr):
    det, tot, fp = set(), 0, 0
    for i, r in enumerate(recs):
        tot += r["n_t"]
        for sc, k, nid in r["m"]:
            if sc > thr:
                if k == "tp": det.add((i, nid))
                elif k == "fp": fp += 1
    return len(det) / max(1, tot), fp / max(1, len(recs))


def boot(recs, pids, fn, n=10000, seed=0):
    rng = np.random.default_rng(seed); up = sorted(set(pids)); pids = np.array(pids)
    idx_of = {p: np.nonzero(pids == p)[0] for p in up}; acc = {}
    for _ in range(n):
        ix = np.concatenate([idx_of[up[j]] for j in rng.choice(len(up), len(up))])
        for k, v in fn([recs[i] for i in ix]).items():
            acc.setdefault(k, []).append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in acc.items()}


def small(recs):
    r = froc_slice(recs); return {str(k): r[k] for k in (0.1, 0.25, 0.5, 1.0)} | {"cpm": r["cpm"]}


# ---------------------------------------------------------------- faza 2 (2D)
def build_fpr():
    import torchvision.models as tvm
    m = tvm.resnet34(weights="IMAGENET1K_V1"); m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 1))
    return m


def fpr_patch(img, y, x, P=FPR_PATCH):
    h = P // 2; pad = np.pad(img, h, constant_values=0.0)
    yi, xi = int(round(y)) + h, int(round(x)) + h
    return pad[yi - h:yi + h, xi - h:xi + h]


_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]; _STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def fpr_tensor(patches):
    return torch.from_numpy(np.stack([(as3(p) - _MEAN) / _STD for p in patches]))


@torch.no_grad()
def fpr_scores(fm, imgs_by_slice, cand_lists, dev, tta=True):
    out = []
    for img, cs in zip(imgs_by_slice, cand_lists):
        if not cs:
            out.append([]); continue
        X = fpr_tensor([fpr_patch(img, c[1], c[2]) for c in cs]).to(dev)
        lg = fm(X)[:, 0]
        if tta:
            lg = (lg + fm(X.flip(3))[:, 0] + fm(X.flip(2))[:, 0] + fm(X.flip(2, 3))[:, 0]) / 4
        out.append(lg.float().cpu().tolist())
    return out


class FprSet(torch.utils.data.Dataset):
    """Kandidati detektora na train presjecima (label po noduli) + centri nodula; isjecak iz PNG simulacije."""

    def __init__(self, items, n):
        self.items, self.n = items, n
        self.pos = [i for i, it in enumerate(items) if it[-1] == 1]; self.neg = [i for i, it in enumerate(items) if it[-1] == 0]

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        rng = np.random.default_rng((k * 7919 + int(time.time() * 1e6)) % 2**32)
        s, z, y, x, lab = self.items[self.pos[rng.integers(len(self.pos))] if rng.random() < 0.3 else self.neg[rng.integers(len(self.neg))]]
        vol = np.load(D.DATA / "vol" / f"{s}.npy", mmap_mode="r")
        f = rng.uniform(0.8, 1.25); P = FPR_PATCH; big = int(round(P / f)) + 8
        h = big // 2; hu = np.pad(np.asarray(vol[z], np.float32), h, constant_values=-1024)
        yi, xi = int(round(y + rng.uniform(-3, 3))) + h, int(round(x + rng.uniform(-3, 3))) + h
        cut = cv2.resize(hu[yi - h:yi + h, xi - h:xi + h], (int(round(big * f)),) * 2, interpolation=cv2.INTER_LINEAR)
        c = cut.shape[0] // 2; p = png_like(cut[c - P // 2:c + P // 2, c - P // 2:c + P // 2], rng)
        if rng.random() < 0.5: p = p[:, ::-1]
        if rng.random() < 0.5: p = p[::-1]
        p = np.rot90(p, int(rng.integers(4)))
        return fpr_tensor([np.ascontiguousarray(p)])[0], torch.tensor(float(lab))


def run_cands(a):
    """Kandidati PNG detektora na presjecima train (za fazu 2), val i test (za izbor i evaluaciju)."""
    out = Path(a.out); dev = torch.device(a.device); scans, nods = D.load_tables(); split = json.loads((out / "split.json").read_text())
    ck = torch.load(out / "det_best.pth", map_location="cpu", weights_only=False)
    model = D.build(); model.load_state_dict(ck["model"]); model.to(dev).eval()
    sets = {"train": slice_set(split["train"][::2], nods, n_neg=6, seed=2),        # pola train skenova: dovoljno
            "val": slice_set(split["val"], nods, n_neg=10, seed=3), "test": slice_set(split["test"], nods, n_neg=10, seed=4)}
    for sp, vs in sets.items():
        variants = ["std"] if sp != "test" else list(EVAL_VARIANTS)
        for var in variants:
            f = out / f"slices_{sp}_{var}.json"
            if f.exists():
                continue
            t0 = time.time(); recs = det_records(model, vs, dev, var, keep=True)
            f.write_text(json.dumps({"slices": vs, "recs": recs}))
            print(f"  {sp} {var}: {len(vs)} presjeka, {time.time() - t0:.0f}s, CPM/presjek {froc_slice(recs)['cpm']:.4f}"); sys.stdout.flush()
    # reference na ISTIM presjecima: det_v1 (bez dotreniravanja) u HU i na PNG (std) — "cijena PNG domene"
    base = D.build(); base.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"]); base.to(dev).eval()
    for sp in ("val", "test"):
        for var in ("hu", "std"):
            f = out / f"slices_{sp}_{var}_base.json"
            if f.exists():
                continue
            recs = det_records(base, sets[sp], dev, var, keep=True)
            f.write_text(json.dumps({"slices": sets[sp], "recs": recs}))
            print(f"  BAZA det_v1 {sp} {var}: CPM/presjek {froc_slice(recs)['cpm']:.4f}"); sys.stdout.flush()
    print("CANDS PNG GOTOV, det epoha", ck["epoch"])


def train_fpr(a):
    out = Path(a.out); dev = torch.device(a.device); torch.manual_seed(a.seed)
    tr = json.loads((out / "slices_train_std.json").read_text()); va = json.loads((out / "slices_val_std.json").read_text())
    items = []
    for v, r in zip(tr["slices"], tr["recs"]):
        for (sc, y, x, n), (_, k, _) in zip(r["cands"], r["m"]):
            if k != "ign":
                items.append((v["scan"], v["z"], y, x, 1 if k == "tp" else 0))
        for nod, cy, cx, d in v["targets"] + v["ignore"]:
            items.append((v["scan"], v["z"], cy, cx, 1))
    print(f"[FPR2D] uzoraka {len(items)} (poz {sum(i[-1] for i in items)})"); sys.stdout.flush()
    dl = torch.utils.data.DataLoader(FprSet(items, a.iters * a.batch_size), a.batch_size, num_workers=a.workers, drop_last=True,
                                     persistent_workers=a.workers > 0)
    fm = build_fpr().to(dev); opt = torch.optim.AdamW(fm.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / steps))))
    vimgs = [load_slice(v) for v in va["slices"]]; best, bad = -1, 0
    for ep in range(1, a.epochs + 1):
        fm.train(); tl = 0; t1 = time.time()
        for X, Y in dl:
            X, Y = X.to(dev), Y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg = fm(X)[:, 0]
            loss = F.binary_cross_entropy_with_logits(lg.float(), Y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        fm.eval()
        sc = fpr_scores(fm, vimgs, [r["cands"] for r in va["recs"]], dev, tta=False)
        r = froc_slice([{"n_t": rr["n_t"], "m": [(s_, k, n) for s_, (_, k, n) in zip(ss, rr["m"])]} for rr, ss in zip(va["recs"], sc)])
        mark = ""
        if r["cpm"] > best:
            best, bad, mark = r["cpm"], 0, " *"; torch.save({"model": fm.state_dict(), "epoch": ep, "val": r}, out / "fpr_best.pth")
        else:
            bad += 1
        print(f"ep {ep:3d} loss {tl / len(dl):.4f} | val CPM/presjek (faza 2) {r['cpm']:.4f} @0.1 {r[0.1]:.3f} @0.5 {r[0.5]:.3f} | "
              f"{time.time() - t1:.0f}s{mark}"); sys.stdout.flush()
        if bad >= a.early_stop:
            print("EARLY STOP"); break
    print("FPR2D GOTOV, best val CPM/presjek", round(best, 4))


# ---------------------------------------------------------------- evaluacija
def run_eval(a):
    out = Path(a.out); dev = torch.device(a.device); scans, nods = D.load_tables(); pid_of = dict(zip(scans.scan, scans.patient_id))
    ck = torch.load(out / "fpr_best.pth", map_location="cpu", weights_only=False)
    fm = build_fpr(); fm.load_state_dict(ck["model"]); fm.to(dev).eval()

    def scored(sp, var):
        d = json.loads((out / f"slices_{sp}_{var}.json").read_text())
        imgs = [load_slice(v, var) for v in d["slices"]]
        f2 = fpr_scores(fm, imgs, [r["cands"] for r in d["recs"]], dev)
        det = [{"n_t": r["n_t"], "m": r["m"]} for r in d["recs"]]
        fpr = [{"n_t": r["n_t"], "m": [(s_, k, n) for s_, (_, k, n) in zip(ss, r["m"])]} for r, ss in zip(d["recs"], f2)]
        return d, det, fpr, f2
    vd, vdet, vfpr, _ = scored("val", "std")
    opts = {"detektor": vdet, "faza2": vfpr}
    val = {k: froc_slice(v)["cpm"] for k, v in opts.items()}
    pick = max(val, key=val.get)
    print("[VAL] CPM/presjek:", val, "->", pick); sys.stdout.flush()
    vrec = opts[pick]
    thr = {f"fp{r}": op_thr(vrec, r) for r in (0.1, 0.25, 0.5, 1.0)}
    res = {"izbor(val)": pick, "val_cpm_po_presjeku": val, "thr(val)": thr, "fpr_epoha": ck["epoch"],
           "bootstrap": "10000, klaster = pacijent", "skup": "centralni presjek svake LUNA16 nodule + 10 presjeka bez nodule po skenu",
           "lazni_nalazi": "po PRESJEKU", "varijante": {}}
    for var in EVAL_VARIANTS:
        d, det, fpr, f2 = scored("test", var)
        rec = fpr if pick == "faza2" else det
        pids = [pid_of[v["scan"]] for v in d["slices"]]
        pos = [i for i, v in enumerate(d["slices"]) if v["targets"]]; neg = [i for i, v in enumerate(d["slices"]) if not v["targets"]]
        rv = {"presjeka": len(rec), "sa_nodulom": len(pos), "bez_nodule": len(neg), "pacijenata": len(set(pids)),
              "froc_po_presjeku": froc_slice(rec), "ci95": boot(rec, pids, small), "detektor_bez_faze2": froc_slice(det)}
        op = {}
        for r, t_ in thr.items():
            sens, fpp = at_thr(rec, t_)
            ci = boot(rec, pids, lambda rr, t_=t_: dict(zip(("sens", "fp_po_presjeku"), at_thr(rr, t_))))
            op[r] = {"thr": t_, "sens": sens, "sens_ci95": ci["sens"], "fp_po_presjeku": fpp, "fp_ci95": ci["fp_po_presjeku"],
                     "fp_na_presjeku_bez_nodule": at_thr([rec[i] for i in neg], t_)[1]}
        rv["radne_tacke(thr val)"] = op
        res["varijante"][var] = rv
        print(var, json.dumps({k: rv[k] for k in ("froc_po_presjeku", "ci95")}, default=str)); sys.stdout.flush()
        if var == "std":
            (out / "per_slice_test.json").write_text(json.dumps(
                {"score": pick, "fields": ["score", "kind", "nodule", "y", "x", "px"],
                 "slices": [{**v, "patient": pids[i], "cands": [[round(s_, 5), k, n, round(c[1], 1), round(c[2], 1), c[3]]
                                                                 for (s_, k, n), c in zip(rec[i]["m"], d["recs"][i]["cands"])]}
                            for i, v in enumerate(d["slices"])]}))
    # reference (det_v1 bez dotreniravanja, isti presjeci): HU jedan presjek i PNG std; upareno konacno(std) - ref
    d_std = json.loads((out / "slices_test_std.json").read_text())
    _, det_s, fpr_s, _ = scored("test", "std"); fin = fpr_s if pick == "faza2" else det_s
    pids = [pid_of[v["scan"]] for v in d_std["slices"]]
    res["reference_det_v1"] = {}
    for var in ("hu", "std"):
        rv_, rt_ = (json.loads((out / f"slices_{sp}_{var}_base.json").read_text()) for sp in ("val", "test"))
        assert [(v["scan"], v["z"]) for v in rt_["slices"]] == [(v["scan"], v["z"]) for v in d_std["slices"]]
        ref = [{"n_t": r["n_t"], "m": r["m"]} for r in rt_["recs"]]
        both = list(zip(fin, ref))
        pair = lambda bb: {k: small([b[0] for b in bb])[k] - small([b[1] for b in bb])[k] for k in ("cpm", "0.25", "1.0")}
        res["reference_det_v1"][var] = {"val_cpm_po_presjeku": froc_slice([{"n_t": r["n_t"], "m": r["m"]} for r in rv_["recs"]])["cpm"],
                                        "test_froc_po_presjeku": froc_slice(ref),
                                        "upareno(konacno_std - ref)": {"point": pair(both), "ci95": boot(both, pids, pair)}}
        print("REF", var, json.dumps(res["reference_det_v1"][var], default=str)); sys.stdout.flush()
    (out / "eval_test.json").write_text(json.dumps(res, indent=1, default=str))
    print("EVAL PNG GOTOV")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["det", "cands", "fpr", "eval"])
    ap.add_argument("--out", default="runs/png_det")
    ap.add_argument("--init", default="runs/det_v1/final.pth")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patches", type=int, default=6000)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--early-stop", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.cmd == "fpr" and a.batch_size == 12:
        a.batch_size, a.lr, a.epochs = 64, 1e-4, 15
    {"det": train_det, "cands": run_cands, "fpr": train_fpr, "eval": run_eval}[a.cmd](a)
