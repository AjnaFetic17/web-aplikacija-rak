"""
LIDC-IDRI detekcija nodula na CIJELOM CT-u — 2.5D ResNet34-UNet.

Stari model je dobijao isjecak sa nodulom u centru, pa nije mogao pronaci nodulu.
Ovdje model gleda cijeli aksijalni presjek (512x512, bez skaliranja; ulaz su 3
susjedna presjeka), a iz mape vjerovatnoce se prave 3D kandidati.

Ocjena kao u LUNA16 izazovu (standard za detekciju nodula):
  - cilj: nodule >= 3 mm koje je oznacilo >= 3 od 4 radiologa (luna16 = 1)
  - ostale oznacene nodule (1-2 citaca) su "irelevantne": pogodak nije ni TP ni FP
  - kandidat pogadja nodulu ako mu je centar unutar poluprecnika nodule
  - FROC: osjetljivost pri 1/8, 1/4, 1/2, 1, 2, 4, 8 laznih po skenu; CPM = prosjek
Split po PACIJENTU; pacijenti iz stare pripreme dobijaju isti split kao u
train_lidc.py (isjecci), pa kasnije faza 2 (malignost) ne vidi test pacijente.

  python -B train_lidc_det.py train --out runs/det_v1
  python -B train_lidc_det.py eval  --out runs/det_v1 [--split test]
"""
import sys, json, math, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.dont_write_bytecode = True
PT2 = Path(__file__).resolve().parents[1] / "cbis"
sys.path.insert(0, str(PT2))
sys.path.insert(0, str(Path(__file__).parent))
from unet import ResNetUNet          # noqa: E402
from losses import FocalLoss         # noqa: E402
from train_lidc import make_split as crop_split   # noqa: E402

DATA = Path(r"D:\Ajna\LIDC_Full2026")
OLD_META = Path(r"D:\Ajna\LIDC-IDRI-2025\meta_info.csv")
HU_MIN, HU_MAX = -1200.0, 600.0
FROC_RATES = (0.125, 0.25, 0.5, 1, 2, 4, 8)


# ---------------------------------------------------------------- podaci / split
def load_tables():
    scans = pd.read_csv(DATA / "scans.csv")
    nods = pd.read_csv(DATA / "nodules.csv")
    return scans, nods


def make_split(scans, nods, seed=42):
    """Isti split kao train_lidc.py za stare pacijente; ostali stratifikovani po LUNA16 noduli."""
    old = pd.read_csv(OLD_META); old = old[~old.is_clean]
    g = old.groupby(["patient_id", "nodule_no"]).malignancy.first().reset_index()
    cs = crop_split([{"pid": int(r.patient_id), "mal": int(r.malignancy)} for r in g.itertuples()], seed)
    split = {k: {f"LIDC-IDRI-{p:04d}" for p in v} for k, v in cs.items()}
    known = set().union(*split.values())
    has_luna = set(scans.loc[scans.n_luna16 > 0, "patient_id"])
    rest = sorted(set(scans.patient_id) - known)
    rng = np.random.default_rng(seed + 1)
    for grp in (sorted(p for p in rest if p in has_luna), sorted(p for p in rest if p not in has_luna)):
        grp = list(grp); rng.shuffle(grp)
        a = int(round(len(grp) * 0.70)); b = a + int(round(len(grp) * 0.15))
        split["train"] |= set(grp[:a]); split["val"] |= set(grp[a:b]); split["test"] |= set(grp[b:])
    return {k: sorted(scans.loc[scans.patient_id.isin(v), "scan"]) for k, v in split.items()}


def window(a):
    return np.clip((np.asarray(a, np.float32) - HU_MIN) / (HU_MAX - HU_MIN), 0, 1)


def slices25(vol, z):
    Z = vol.shape[0]
    return np.stack([vol[min(max(z + d, 0), Z - 1)] for d in (-1, 0, 1)])


class PatchSet(torch.utils.data.Dataset):
    """Nasumicni 2.5D patch-evi; p_pos udio patch-eva sadrzi nodulu."""

    def __init__(self, scans, nods, n, patch=256, p_pos=0.5, seed=0, p_single=0.0):
        self.scans = list(scans); self.n, self.patch, self.p_pos, self.p_single = n, patch, p_pos, p_single
        nd = nods[nods.scan.isin(self.scans) & (nods.consensus_voxels > 0)]
        self.pos = nd[["scan", "z0", "z1", "cy", "cx"]].values.tolist()
        self.depth = dict(zip(pd.read_csv(DATA / "scans.csv").scan, pd.read_csv(DATA / "scans.csv").z))
        self.seed = seed

    def __len__(self):
        return self.n

    def _open(self, s):
        return (np.load(DATA / "vol" / f"{s}.npy", mmap_mode="r"),
                np.load(DATA / "mask" / f"{s}.npy", mmap_mode="r"))

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed * 1_000_003 + i + int(time.time() * 1e3) % 100000)
        P, half = self.patch, self.patch // 2
        if rng.random() < self.p_pos and self.pos:
            s, z0, z1, cy, cx = self.pos[rng.integers(len(self.pos))]
            z = int(rng.integers(z0, z1))
            cy = int(cy + rng.integers(-half + 24, half - 24)); cx = int(cx + rng.integers(-half + 24, half - 24))
        else:
            s = self.scans[rng.integers(len(self.scans))]
            z = int(rng.integers(0, self.depth[s]))
            cy, cx = int(rng.integers(half, 512 - half)), int(rng.integers(half, 512 - half))
        vol, msk = self._open(s)
        cy = min(max(cy, half), 512 - half); cx = min(max(cx, half), 512 - half)
        x = window(slices25(vol, z)[:, cy - half:cy + half, cx - half:cx + half])
        if rng.random() < self.p_single:             # jedan presjek u sva 3 kanala (web: jedan PNG presjek)
            x = np.repeat(x[1:2], 3, 0)
        m = (np.asarray(msk[z, cy - half:cy + half, cx - half:cx + half]) > 0).astype(np.float32)
        if rng.random() < 0.5: x, m = x[:, :, ::-1], m[:, ::-1]
        if rng.random() < 0.5: x, m = x[:, ::-1], m[::-1]
        r = int(rng.integers(4)); x, m = np.rot90(x, r, (1, 2)), np.rot90(m, r)
        if rng.random() < 0.5:                       # zamijeni susjedne presjeke (smjer z)
            x = x[::-1]
        x = np.clip(x * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05), 0, 1)
        return (torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(m))[None],
                torch.tensor(-1.0))


# ---------------------------------------------------------------- inferencija + FROC
@torch.no_grad()
def predict_scan(model, scan, dev, tta=False, bs=8, single=False):
    """Vraca LOGIT mapu (float32, prosjek preko TTA). Vjerovatnoca = sigmoid(logit) se racuna kod poziva.
    single=True: svaki presjek sam (ponovljen u 3 kanala), kao kad web dobije jedan PNG presjek.
    Skor kandidata MORA biti logit: logiti idu do ~35, pa je sigmoid i u float32 tacno 1.0 za sigurne
    kandidate (ep4: TP i FP izjednaceni na 1.0 -> osjetljivost 0 pri 1-4 FP/sken). Pouka iz 3D v2 (float16)."""
    vol = np.load(DATA / "vol" / f"{scan}.npy", mmap_mode="r")
    Z = vol.shape[0]
    out = np.zeros((Z, 512, 512), np.float32)
    inp = (lambda z: np.repeat(np.asarray(vol[z])[None], 3, 0)) if single else (lambda z: slices25(vol, z))
    flips = [(), (3,), (2,), (2, 3)] if tta else [()]
    for z0 in range(0, Z, bs):
        X = torch.from_numpy(np.stack([window(inp(z)) for z in range(z0, min(Z, z0 + bs))])).to(dev)
        acc = 0
        for f in flips:
            xi = X.flip(f) if f else X
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                s, _ = model(xi)
            s = s.float()
            acc = acc + (s.flip(f) if f else s)
        out[z0:z0 + len(X)] = (acc / len(flips))[:, 0].cpu().numpy()
    return out


def candidates(prob, lo=0.2, min_vox=3, score=None):
    """3D komponente iznad lo (26-susjedstvo); score = max vjerovatnoca; centar tezinski.

    Konsenzus maske velikih nodula znaju imati sitne odvojene fragmente uz rub; kao
    zasebni kandidati bili bi lazno pozitivni iako su dio iste nodule (provjereno na
    savrsenoj predikciji). Zato se kandidat ciji centar pada u okvir (+2 voksela)
    veceg kandidata spaja s njim.
    """
    from scipy import ndimage
    lab, n = ndimage.label(prob > lo, structure=np.ones((3, 3, 3)))
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    p32 = prob.astype(np.float32)
    mx = ndimage.maximum(p32 if score is None else score, lab, idx)      # 2.5D: score = logit
    cnt = ndimage.sum(np.ones_like(lab, np.uint8), lab, idx)
    com = ndimage.center_of_mass(p32, lab, idx); boxes = ndimage.find_objects(lab)
    order = np.argsort(-cnt)
    kept = []
    for i in order:
        c = com[i]
        host = next((k for k in kept if all(boxes[k][d].start - 2 <= c[d] < boxes[k][d].stop + 2 for d in range(3))), None)
        if host is None:
            kept.append(i)
    return [(float(mx[i]), com[i][0], com[i][1], com[i][2], int(cnt[i])) for i in kept if cnt[i] >= min_vox]


def match(cands, snods, sp_z, sp_xy, mode="luna16"):
    """Vraca (lista (score, 'tp'|'fp'|'ign', nodule_id)), broj ciljnih nodula.

    mode="luna16": cilj su nodule >= 3 citaca, ostale su irelevantne (LUNA16 pravilo)
    mode="all":    cilj je SVAKA LIDC-IDRI nodula (i ona koju je oznacio 1 radiolog)
    """
    out = []
    snods = snods[snods.consensus_voxels > 0]
    if mode == "all":
        tgt, irr = snods, snods.iloc[0:0]
    else:
        tgt = snods[snods.luna16 == 1]; irr = snods[snods.luna16 == 0]
    for sc, z, y, x, _ in cands:
        kind, nid = "fp", -1
        for T, lab in ((tgt, "tp"), (irr, "ign")):
            if len(T):
                d = np.sqrt(((T.cz - z) * sp_z) ** 2 + ((T.cy - y) * sp_xy) ** 2 + ((T.cx - x) * sp_xy) ** 2)
                r = np.maximum(T.diameter_mm / 2, 1.5)
                hit = np.nonzero(d.values <= r.values)[0]
                if len(hit):
                    kind, nid = lab, int(T.nodule.values[hit[np.argmin(d.values[hit])]]); break
        out.append((sc, kind, nid))
    return out, len(tgt)


def froc(per_scan):
    """per_scan: lista (matches, n_tgt). Vraca osjetljivost po FP stopama i CPM."""
    n_scans = len(per_scan); n_tgt = sum(t for _, t in per_scan)
    best = {}; fps = []
    for si, (ms, _) in enumerate(per_scan):
        for sc, kind, nid in ms:
            if kind == "tp":
                best[(si, nid)] = max(best.get((si, nid), -np.inf), sc)   # -inf: skor moze biti logit < 0
            elif kind == "fp":
                fps.append(sc)
    tp_scores = np.sort(np.array(list(best.values())))[::-1]; fps = np.sort(np.array(fps))[::-1]
    res = {}
    for rate in FROC_RATES:
        k = int(math.floor(rate * n_scans))            # dozvoljeno FP-ova
        thr = fps[k] if k < len(fps) else -np.inf      # prag strogo iznad (k+1)-og FP-a
        res[rate] = float((tp_scores > thr).sum() / max(1, n_tgt))
    res["cpm"] = float(np.mean([res[r] for r in FROC_RATES]))
    res["max_sens"] = float(len(tp_scores) / max(1, n_tgt)); res["n_targets"] = int(n_tgt)
    res["n_scans"] = n_scans
    return res


def run_split(model, scans_tab, nods, names, dev, tta, keep_dice=False, mode="luna16", cands_out=None, single=False):
    per, dice_i, dice_t = [], 0, 0
    for s in names:
        row = scans_tab[scans_tab.scan == s].iloc[0]
        lg = predict_scan(model, s, dev, tta, single=single)
        prob = 1.0 / (1.0 + np.exp(-lg))
        cs = candidates(prob, score=lg)
        if cands_out is not None:
            cands_out[s] = cs
        ms, nt = match(cs, nods[nods.scan == s], row.slice_spacing, row.pixel_spacing, mode)
        per.append((ms, nt))
        if keep_dice:
            m = np.load(DATA / "mask" / f"{s}.npy", mmap_mode="r") > 0
            b = prob > 0.5
            dice_i += int((b & m).sum()); dice_t += int(b.sum() + m.sum())
    return per, (2 * dice_i / max(1, dice_t) if keep_dice else None)


# ---------------------------------------------------------------- trening
_FOCAL = FocalLoss(alpha=0.75, gamma=2.0)


def seg_loss(logits, m):
    """Focal na svim patch-evima + soft Dice SAMO na patch-evima koji sadrze nodulu.
    Dice po uzorku na praznom patch-u nagradjuje "ne predvidi nista"; tako je 3D v1 kolabirao
    na nulu. Pola patch-eva je nasumicno (vecinom prazno), pa vrijedi i ovdje."""
    f = _FOCAL(logits, m)
    pos = m.flatten(1).sum(1) > 0
    if not bool(pos.any()):
        return f
    p = torch.sigmoid(logits[pos]).flatten(1); t = m[pos].flatten(1)
    dice = 1 - ((2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)).mean()
    return f + dice


def build():
    return ResNetUNet(in_channels=3, cls_pool="avg", pretrained=True, dropout=0.5)


def train(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device); torch.manual_seed(a.seed)
    scans, nods = load_tables()
    split = make_split(scans, nods, a.seed)
    (out / "split.json").write_text(json.dumps(split))
    for k, v in split.items():
        sub = nods[nods.scan.isin(v)]
        print(f"[SPLIT] {k}: skenova {len(v)}, nodula {len(sub)}, LUNA16 nodula {int(sub.luna16.sum())}")
    val_names = split["val"][:: max(1, len(split["val"]) // a.val_scans)][:a.val_scans]
    ds = PatchSet(split["train"], nods, a.patches, a.patch, a.p_pos, a.seed, a.p_single)
    dl = torch.utils.data.DataLoader(ds, a.batch_size, shuffle=False, num_workers=a.workers,
                                     drop_last=True, persistent_workers=a.workers > 0)
    model = build().to(dev)
    enc = list(model.encoder_parameters()); encid = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in encid]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr * 0.1}, {"params": rest, "lr": a.lr}], weight_decay=1e-4)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 300) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / steps))))
    start, best, bad = 1, -1.0, 0
    if a.resume and (out / "last.pth").exists():
        ck = torch.load(out / "last.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, bad = ck["epoch"] + 1, ck["best"], ck["bad"]
        print(f"[RESUME] od epohe {start}, best CPM {best:.4f}")
    for ep in range(start, a.epochs + 1):
        ds.seed = a.seed * 1000 + ep
        model.train(); tl = 0; t1 = time.time()
        for X, M, y in dl:
            X, M, y = X.to(dev, non_blocking=True), M.to(dev), y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                s, c = model(X)
            loss = seg_loss(s.float(), M)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tl += loss.item()
        msg = f"ep {ep:3d} loss {tl / len(dl):.4f} | {time.time() - t1:.0f}s"
        if ep % a.val_every == 0 or ep == a.epochs:
            model.eval(); t2 = time.time()
            per, _ = run_split(model, scans, nods, val_names, dev, tta=False)
            r = froc(per)
            mark = ""
            if r["cpm"] > best:
                best, bad, mark = r["cpm"], 0, " *"
                torch.save({"model": model.state_dict(), "epoch": ep, "val": r, "split": split}, out / "best.pth")
            else:
                bad += 1
            msg += (f" | val CPM {r['cpm']:.4f} sens@1FP {r[1]:.3f} @4FP {r[4]:.3f} max {r['max_sens']:.3f}"
                    f" ({len(val_names)} skenova, {time.time() - t2:.0f}s){mark}")
        print(msg); sys.stdout.flush()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best, "bad": bad}, out / "last.pth")
        if bad >= a.early_stop:
            print("EARLY STOP"); break
    print("TRENING GOTOV, best val CPM", round(best, 4))


def boot_cpm(per, pids, n=1000, seed=0):
    rng = np.random.default_rng(seed); up = sorted(set(pids)); pids = np.array(pids)
    vals = []
    for _ in range(n):
        pick = rng.choice(up, len(up))
        idx = np.concatenate([np.nonzero(pids == p)[0] for p in pick])
        vals.append(froc([per[i] for i in idx])["cpm"])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def run_select(a):
    """Izbor checkpointa na CIJELOJ validaciji (best.pth je izabran na 30 skenova — sum; pouka iz 3D v2)."""
    import shutil
    out = Path(a.out); dev = torch.device(a.device)
    scans, nods = load_tables(); split = json.loads((out / "split.json").read_text())
    res = {}
    for name in ("best.pth", "last.pth"):
        ck = torch.load(out / name, map_location="cpu", weights_only=False)
        model = build(); model.load_state_dict(ck["model"]); model.to(dev).eval()
        per, _ = run_split(model, scans, nods, split["val"], dev, tta=False)
        r = froc(per); res[name] = {"epoch": ck["epoch"], "val_cpm_luna16": r["cpm"], "sens@1": r[1], "sens@4": r[4],
                                    "max_sens": r["max_sens"], "val_scans": len(split["val"])}
        print(name, res[name]); sys.stdout.flush()
    pick = max(res, key=lambda k: res[k]["val_cpm_luna16"])
    shutil.copyfile(out / pick, out / "final.pth")
    (out / "select_val.json").write_text(json.dumps({"izabran": pick, **res}, indent=1))
    print("IZBOR", pick, "-> final.pth")


def run_eval(a):
    """Val (pragovi) + test jednom, u dva nacina: 3sl = 3 susjedna presjeka, 1sl = jedan presjek (web PNG).
    Isti format kao 3D: FROC/CPM, CI klaster bootstrap 10000 po pacijentu, radne tacke sa val, per_scan JSON."""
    import train_lidc_3d as T3
    out = Path(a.out); dev = torch.device(a.device)
    ckp = out / "final.pth" if (out / "final.pth").exists() else out / "best.pth"
    ck = torch.load(ckp, map_location="cpu", weights_only=False)
    model = build(); model.load_state_dict(ck["model"]); model.to(dev).eval()
    scans, nods = load_tables(); split = json.loads((out / "split.json").read_text())
    tab = scans.set_index("scan"); pid_of = dict(zip(scans.scan, scans.patient_id))
    n_nod = nods.groupby("scan").size()                     # isto kao 3D eval (cisti skenovi)
    for mode, single in (("3sl", False), ("1sl", True)):
        cand = {}
        for sp in ("val", "test"):
            f = out / f"cands_{sp}_{mode}.json"
            if f.exists():
                cand[sp] = json.loads(f.read_text()); continue
            t0, cc = time.time(), {}
            for i, s in enumerate(split[sp]):
                lg = predict_scan(model, s, dev, tta=a.tta, single=single)
                cc[s] = [[float(c[0]), float(c[1]), float(c[2]), float(c[3]), int(c[4])]
                         for c in candidates(1.0 / (1.0 + np.exp(-lg)), score=lg)]
                if (i + 1) % 25 == 0:
                    print(f"  {mode} {sp} {i + 1}/{len(split[sp])} {time.time() - t0:.0f}s"); sys.stdout.flush()
            f.write_text(json.dumps(cc)); cand[sp] = cc

        def per_for(sp, m):
            return [match([tuple(c) for c in cand[sp][s]], nods[nods.scan == s], tab.loc[s, "slice_spacing"],
                          tab.loc[s, "pixel_spacing"], m) for s in split[sp]]
        vl, va = per_for("val", "luna16"), per_for("val", "all")
        thr = {f"fp{k}_{m}": T3.op_threshold(p, k) for k in (1, 4, 8) for m, p in (("luna16", vl), ("all", va))}
        tn = split["test"]; pl, pa = per_for("test", "luna16"), per_for("test", "all")
        pids = [pid_of[s] for s in tn]
        clean = [i for i, s in enumerate(tn) if n_nod.get(s, 0) == 0]
        thin = [i for i, s in enumerate(tn) if tab.loc[s, "slice_thickness"] <= 2.5]
        res = {"checkpoint": str(ckp.name), "epoch": ck["epoch"], "mode": mode, "tta": a.tta,
               "val_cpm_luna16": froc(vl)["cpm"], "thr(val)": thr, "scans": len(tn), "patients": len(set(pids)),
               "clean_scans(no annotated nodule)": len(clean), "bootstrap": "10000, klaster = pacijent",
               "luna16": froc(pl), "all_lidc_nodules": froc(pa), "luna16_like(thickness<=2.5mm)": froc([pl[i] for i in thin]),
               "luna16_ci95": T3.boot(pl, pids, T3.froc_small), "all_lidc_ci95": T3.boot(pa, pids, T3.froc_small)}
        op = {}
        for name, per in (("luna16", pl), ("all", pa)):
            for k in (1, 4, 8):
                t_ = thr[f"fp{k}_{name}"]; sens, fpr = T3.at_threshold(per, t_)
                ci = T3.boot(per, pids, lambda pp, t_=t_: dict(zip(("sens", "fp_per_scan"), T3.at_threshold(pp, t_))))
                op[f"{name}@val_thr_{k}FP"] = {"thr": t_, "sens": sens, "sens_ci95": ci["sens"], "fp_per_scan": fpr,
                                               "fp_per_scan_ci95": ci["fp_per_scan"],
                                               "fp_per_clean_scan": T3.at_threshold([per[i] for i in clean], t_)[1] if clean else None}
        res["operating_points(thr from val)"] = op
        print(json.dumps(res, indent=1, default=str)); sys.stdout.flush()
        (out / f"eval_{mode}_test.json").write_text(json.dumps(res, indent=1, default=str))
        per_scan = [{"scan": s, "patient": pid_of[s], "n_nodules": int(n_nod.get(s, 0)), "n_targets_luna16": pl[i][1],
                     "n_targets_all": pa[i][1],
                     "cands": [[round(c[0], 6), pl[i][0][j][1], pl[i][0][j][2], pa[i][0][j][1], pa[i][0][j][2],
                                round(c[1], 1), round(c[2], 1), round(c[3], 1), c[4]] for j, c in enumerate(cand["test"][s])]}
                    for i, s in enumerate(tn)]
        (out / f"per_scan_test_{mode}.json").write_text(json.dumps(
            {"score": f"max LOGIT komponente (2.5D, {mode}; komponente = sigmoid > 0.2); z = presjek, y/x = piksel ORIGINALNOG volumena",
             "fields": ["score", "kind_luna16", "nodule_luna16", "kind_all", "nodule_all", "z", "y", "x", "vox"],
             "scans": per_scan}))
    print("EVAL 2.5D GOTOV")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "select", "eval"])
    ap.add_argument("--out", default="runs/det_v1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patches", type=int, default=6000, help="patch-eva po epohi")
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--p-pos", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--val-scans", type=int, default=30)
    ap.add_argument("--val-every", type=int, default=2)
    ap.add_argument("--early-stop", type=int, default=5, help="u broju validacija")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--p-single", type=float, default=0.3, help="udio patch-eva sa jednim presjekom u 3 kanala")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    # 03.10.: eval BEZ TTA po defaultu (kao 3D detektor); sa 4 flipa eval 2 nacina x val+test traje ~22 h na T550
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    # 02.10.2026: faza "odziv" za CBIS ubacena izmedju kalc 40 i 2.5D (vlasnica). Lanac run_lidc_rest2.sh
    # se ne mijenja dok radi, pa 2.5D ceka ovdje (bez GPU-a) dok postoji runs/PAUZA_CBIS.
    while Path("runs/PAUZA_CBIS").exists():
        time.sleep(60)
    {"train": train, "select": run_select, "eval": run_eval}[a.cmd](a)
