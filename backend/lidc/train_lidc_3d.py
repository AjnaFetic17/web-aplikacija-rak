"""
LIDC-IDRI detekcija nodula — 3D UNet na izotropnim 1 mm volumenima.

Zasto 3D: nodula je kuglasta, a krvni sud je cijev. Na jednom presjeku izgledaju
isto (okrugla mrlja); tek kroz vise presjeka se vidi razlika. 2.5D model vidi 3
presjeka (3-15 mm zavisno od skena), 3D model vidi kocku 96 mm.

  - UNet3D sa rezidualnim blokovima, InstanceNorm (batch je 1, BatchNorm tu ne radi)
  - fp32, NE bf16: na T550 (Turing) 3D konvolucija u bf16 nema pravu podrsku —
    izmjereno 13.2 s/it i 3.5 GB (bf16) naspram 1.8 s/it i 2.4 GB (fp32), 24 kanala.
    Prva verzija (24 kanala, batch 2, bf16) je presla 4 GB i 2.5 h nije zavrsila epohu.
    Izabrano 16 kanala, batch 1: 1.6 GB, 0.9 s/it (najvise uzoraka po satu uz sigurnu memoriju).
  - patch 96^3, pola patch-eva sadrzi nodulu
  - inferencija kliznim prozorom (Gaussove tezine) + flip TTA
  - ocjena ista kao 2.5D (train_lidc_det.py): FROC/CPM po LUNA16 pravilu i po SVIM
    LIDC-IDRI nodulama, isti split po pacijentu -> poredjenje 2.5D vs 3D je upareno

  python -B train_lidc_3d.py train --out runs/det3d_v2
  python -B train_lidc_3d.py eval  --out runs/det3d_v1 --split test
"""
import sys, json, math, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
from train_lidc_det import (candidates, match, froc, boot_cpm, make_split,   # noqa: E402
                            load_tables as load_full, HU_MIN, HU_MAX)

ISO = Path(r"D:\Ajna\LIDC_Iso1mm")
P = 96
AMP = False   # vidi zaglavlje: bf16 je na ovoj kartici sporiji za 3D


# ---------------------------------------------------------------- model
class Res(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, stride, 1, bias=False); self.n1 = nn.InstanceNorm3d(cout, affine=True)
        self.c2 = nn.Conv3d(cout, cout, 3, 1, 1, bias=False); self.n2 = nn.InstanceNorm3d(cout, affine=True)
        self.skip = None if (cin == cout and stride == 1) else nn.Sequential(
            nn.Conv3d(cin, cout, 1, stride, bias=False), nn.InstanceNorm3d(cout, affine=True))

    def forward(self, x):
        y = F.leaky_relu(self.n1(self.c1(x)), 0.01)
        y = self.n2(self.c2(y))
        return F.leaky_relu(y + (x if self.skip is None else self.skip(x)), 0.01)


class UNet3D(nn.Module):
    """Enkoder -> bottleneck -> dekoder sa skip konekcijama, sve u 3D."""

    def __init__(self, ch=(16, 32, 64, 128, 256)):
        super().__init__()
        self.stem = Res(1, ch[0])
        self.down = nn.ModuleList([nn.Sequential(Res(ch[i], ch[i + 1], 2), Res(ch[i + 1], ch[i + 1]))
                                   for i in range(len(ch) - 1)])
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i + 1], ch[i], 2, 2) for i in reversed(range(len(ch) - 1))])
        self.dec = nn.ModuleList([Res(2 * ch[i], ch[i]) for i in reversed(range(len(ch) - 1))])
        self.out = nn.Conv3d(ch[0], 1, 1)
        nn.init.zeros_(self.out.bias); nn.init.normal_(self.out.weight, 0, 0.01)

    def forward(self, x):
        skips = [self.stem(x)]
        for d in self.down:
            skips.append(d(skips[-1]))
        y = skips.pop()
        for up, dec in zip(self.up, self.dec):
            y = dec(torch.cat([up(y), skips.pop()], 1))
        return self.out(y)


# ---------------------------------------------------------------- podaci
def window(a):
    return np.clip((np.asarray(a, np.float32) - HU_MIN) / (HU_MAX - HU_MIN), 0, 1)


def load_iso():
    return pd.read_csv(ISO / "scans.csv"), pd.read_csv(ISO / "nodules.csv")


def crop(arr, c, size=P, fill=0):
    """Kocka size^3 oko centra c (z, y, x); van volumena se puni sa fill."""
    out = np.full((size,) * 3, fill, arr.dtype)
    lo = [int(round(ci)) - size // 2 for ci in c]
    src = tuple(slice(max(0, l), min(n, l + size)) for l, n in zip(lo, arr.shape))
    dst = tuple(slice(s.start - l, s.stop - l) for s, l in zip(src, lo))
    out[dst] = arr[src]
    return out


class CubeSet(torch.utils.data.Dataset):
    def __init__(self, names, scans, nods, n, p_pos=0.5, hard=None, p_hard=0.0, strong_aug=False):
        self.names, self.n, self.p_pos = list(names), n, p_pos
        nd = nods[nods.scan.isin(self.names) & (nods.consensus_voxels > 0)]
        self.pos = nd[["scan", "cz", "cy", "cx"]].values.tolist()
        self.shape = {r.scan: (r.z, r.y, r.x) for r in scans.itertuples()}
        # v3: tvrdi negativi = mjesta gdje je detektor v2 dao lazni nalaz na train skenovima
        self.hard = hard or []; self.p_hard = p_hard if self.hard else 0.0; self.strong = strong_aug

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng((i * 7919 + int(time.time() * 1e6)) % 2**32)
        u = rng.random()
        if u < self.p_pos and self.pos:
            s, cz, cy, cx = self.pos[rng.integers(len(self.pos))]
            c = np.array([cz, cy, cx]) + rng.integers(-36, 37, 3)
        elif u < self.p_pos + self.p_hard:
            s, cz, cy, cx = self.hard[rng.integers(len(self.hard))]
            c = np.array([cz, cy, cx]) + rng.integers(-24, 25, 3)
        else:
            s = self.names[rng.integers(len(self.names))]
            c = [rng.integers(0, d) for d in self.shape[s]]
        v = np.load(ISO / "vol" / f"{s}.npy", mmap_mode="r"); m = np.load(ISO / "mask" / f"{s}.npy", mmap_mode="r")
        if self.strong and rng.random() < 0.5:
            # skaliranje +-15%: isijeci vecu/manju kocku pa vrati na P (nodule razlicite velicine)
            from scipy import ndimage
            f = rng.uniform(0.85, 1.15); big = int(round(P * f))
            xb = crop(v, c, size=big, fill=-1024).astype(np.float32); yb = (crop(m, c, size=big) > 0).astype(np.float32)
            z = P / big
            x = window(ndimage.zoom(xb, z, order=1)[:P, :P, :P]); y = (ndimage.zoom(yb, z, order=1)[:P, :P, :P] > 0.5).astype(np.float32)
            if x.shape != (P, P, P):
                x = np.pad(x, [(0, P - d) for d in x.shape]); y = np.pad(y, [(0, P - d) for d in y.shape])
        else:
            x = window(crop(v, c, fill=-1024)); y = (crop(m, c) > 0).astype(np.float32)
        for ax in range(3):
            if rng.random() < 0.5:
                x, y = np.flip(x, ax), np.flip(y, ax)
        r = int(rng.integers(4)); x, y = np.rot90(x, r, (1, 2)), np.rot90(y, r, (1, 2))
        x = np.clip(x * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05), 0, 1)
        if self.strong:
            if rng.random() < 0.3:
                x = np.clip(x, 0, 1) ** rng.uniform(0.8, 1.25)            # gamma
            if rng.random() < 0.3:
                x = np.clip(x + rng.normal(0, 0.02, x.shape).astype(np.float32), 0, 1)   # sum
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None], torch.from_numpy(np.ascontiguousarray(y))[None]


def seg_loss(logits, y):
    """BCE na svim patch-evima + soft Dice SAMO na patch-evima koji sadrze nodulu.

    v1 je racunao Dice i na praznim kockama. Sa batch 1 to je pola koraka u kojima
    je jedini nacin da Dice bude savrsen - ne predvidjeti nista. Model je kolabirao
    na "uvijek nula": gubitak se zaglavio na ~0.55 (= 0.5 Dice na pozitivnim +
    0 na praznim), a na kocki sa nodulom u centru max vjerovatnoca je bila 0.000.
    """
    bce = F.binary_cross_entropy_with_logits(logits, y)
    pos = y.flatten(1).sum(1) > 0
    if not bool(pos.any()):
        return bce
    p = torch.sigmoid(logits[pos]); t = y[pos]
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return bce + dice


# ---------------------------------------------------------------- inferencija
def gauss(size=P, sigma=0.125):
    g = np.exp(-((np.arange(size) - (size - 1) / 2) ** 2) / (2 * (sigma * size) ** 2))
    w = g[:, None, None] * g[None, :, None] * g[None, None, :]
    return torch.from_numpy((w / w.max()).astype(np.float32)).clamp_min(1e-3)


@torch.no_grad()
def predict_volume(model, name, dev, tta=False, stride=64, bs=2):
    v = np.load(ISO / "vol" / f"{name}.npy", mmap_mode="r")
    shp = v.shape
    pad = [max(0, P - s) for s in shp]
    x = window(np.pad(np.asarray(v), [(0, p) for p in pad], constant_values=-1024))
    S = x.shape
    starts = [sorted(set(list(range(0, S[d] - P + 1, stride)) + [S[d] - P])) for d in range(3)]
    boxes = [(a, b, c) for a in starts[0] for b in starts[1] for c in starts[2]]
    acc = torch.zeros(S, dtype=torch.float32); wsum = torch.zeros(S, dtype=torch.float32)
    w = gauss().to(dev)
    flips = [(), (4,), (3,), (3, 4)] if tta else [()]
    xt = torch.from_numpy(x)
    for i in range(0, len(boxes), bs):
        bb = boxes[i:i + bs]
        X = torch.stack([xt[a:a + P, b:b + P, c:c + P] for a, b, c in bb])[:, None].to(dev)
        pr = 0
        for f in flips:
            xi = X.flip(f) if f else X
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP and dev.type == "cuda"):
                o = model(xi)
            o = torch.sigmoid(o.float())
            pr = pr + (o.flip(f) if f else o)
        pr = (pr / len(flips))[:, 0] * w
        for (a, b, c), p in zip(bb, pr.cpu()):
            acc[a:a + P, b:b + P, c:c + P] += p
            wsum[a:a + P, b:b + P, c:c + P] += w.cpu()
    prob = (acc / wsum.clamp_min(1e-6)).numpy()[:shp[0], :shp[1], :shp[2]]
    return prob.astype(np.float32)   # float16 je saturirao skor kandidata na 1.0 (v2)


def run_split(model, names, nods, dev, tta, dice=False, cands_out=None):
    per_l, per_a, di, dt = [], [], 0, 0
    for s in names:
        prob = predict_volume(model, s, dev, tta)
        cs = candidates(prob)
        if cands_out is not None:
            cands_out[s] = cs
        sn = nods[nods.scan == s]
        per_l.append(match(cs, sn, 1.0, 1.0, "luna16")); per_a.append(match(cs, sn, 1.0, 1.0, "all"))
        if dice:
            m = np.load(ISO / "mask" / f"{s}.npy", mmap_mode="r") > 0; b = prob > 0.5
            di += int((b & m).sum()); dt += int(b.sum() + m.sum())
    return per_l, per_a, (2 * di / max(1, dt) if dice else None)


# ---------------------------------------------------------------- trening / eval
def get_split(seed=42):
    fs, fn = load_full()
    return make_split(fs, fn, seed)


def train(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device); torch.manual_seed(a.seed)
    scans, nods = load_iso()
    split = get_split(a.seed)
    split = {k: [s for s in v if s in set(scans.scan)] for k, v in split.items()}
    (out / "split.json").write_text(json.dumps(split))
    for k, v in split.items():
        sub = nods[nods.scan.isin(v)]
        print(f"[SPLIT] {k}: skenova {len(v)}, nodula {len(sub)}, LUNA16 {int(sub.luna16.sum())}")
    val_names = split["val"][:: max(1, len(split["val"]) // a.val_scans)][:a.val_scans]
    hard = []
    if a.hard_cands:
        hc = json.loads(Path(a.hard_cands).read_text())
        for s_, cs in hc.items():
            ms, _ = match([(c["max"], c["z"], c["y"], c["x"], c["vox"]) for c in cs], nods[nods.scan == s_], 1.0, 1.0, "all")
            hard += [(s_, c["z"], c["y"], c["x"]) for c, (_, k, _) in zip(cs, ms) if k == "fp" and s_ in set(split["train"])]
        print(f"[HARD] tvrdih negativa (FP detektora na train skenovima): {len(hard)}"); sys.stdout.flush()
    ds = CubeSet(split["train"], scans, nods, a.iters * a.batch_size, a.p_pos, hard, a.p_hard, a.strong_aug)
    dl = torch.utils.data.DataLoader(ds, a.batch_size, num_workers=a.workers, drop_last=True,
                                     persistent_workers=a.workers > 0)
    model = UNet3D().to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"])
        print(f"[INIT] tezine iz {a.init}")
    print(f"[MODEL] UNet3D {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parametara")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * a.iters
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / steps))))
    start, best, bad = 1, -1.0, 0
    if a.resume and (out / "last.pth").exists():
        ck = torch.load(out / "last.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, bad = ck["epoch"] + 1, ck["best"], ck["bad"]
        print(f"[RESUME] od epohe {start}, best CPM {best:.4f}")
    for ep in range(start, a.epochs + 1):
        model.train(); tl = 0; t1 = time.time(); pm = 0.0
        for X, Y in dl:
            X, Y = X.to(dev, non_blocking=True), Y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP and dev.type == "cuda"):
                o = model(X)
            loss = seg_loss(o.float(), Y)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            opt.step(); sched.step(); tl += loss.item()
            with torch.no_grad():
                pm = max(pm, float(torch.sigmoid(o.float()).max())) if Y.sum() > 0 else pm
        msg = f"ep {ep:3d} loss {tl / len(dl):.4f} | max p na pozitivnim {pm:.3f} | {time.time() - t1:.0f}s"
        if ep % a.val_every == 0 or ep == a.epochs:
            model.eval(); t2 = time.time()
            pl, pa, _ = run_split(model, val_names, nods, dev, tta=False)
            r, ra = froc(pl), froc(pa)
            mark = ""
            if r["cpm"] > best:
                best, bad, mark = r["cpm"], 0, " *"
                torch.save({"model": model.state_dict(), "epoch": ep, "val": r, "split": split}, out / "best.pth")
            else:
                bad += 1
            msg += (f" | val CPM LUNA16 {r['cpm']:.4f} (sens@1FP {r[1]:.3f} @4FP {r[4]:.3f}) | svi LIDC "
                    f"{ra['cpm']:.4f} ({len(val_names)} sk, {time.time() - t2:.0f}s){mark}")
        print(msg); sys.stdout.flush()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best, "bad": bad}, out / "last.pth")
        if bad >= a.early_stop:
            print("EARLY STOP"); break
    print("TRENING GOTOV, best val CPM", round(best, 4))


def op_threshold(per, fp_per_scan):
    """Prag pri kojem je broj lazno pozitivnih po skenu = fp_per_scan (kandidati strogo iznad)."""
    fps = np.sort([sc for ms, _ in per for sc, k, _ in ms if k == "fp"])[::-1]
    k = int(fp_per_scan * len(per))
    return float(fps[k]) if k < len(fps) else -1e9   # logiti mogu biti < 0


def at_threshold(per, thr):
    """Osjetljivost i FP po skenu pri fiksnom pragu (sa validacije)."""
    det, tot, fp = set(), 0, 0
    for si, (ms, nt) in enumerate(per):
        tot += nt
        for sc, k, nid in ms:
            if sc > thr:
                if k == "tp": det.add((si, nid))
                elif k == "fp": fp += 1
    return len(det) / max(1, tot), fp / max(1, len(per))


def boot(per, pids, fn, n=10000, seed=0):
    """Klaster bootstrap po PACIJENTU; fn(per) -> dict brojeva. Vraca 95% CI po kljucu."""
    rng = np.random.default_rng(seed); up = sorted(set(pids)); pids = np.array(pids)
    idx_of = {p: np.nonzero(pids == p)[0] for p in up}
    acc = {}
    for _ in range(n):
        pick = rng.choice(len(up), len(up))
        idx = np.concatenate([idx_of[up[j]] for j in pick])
        for k, v in fn([per[i] for i in idx]).items():
            acc.setdefault(k, []).append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in acc.items()}


def froc_small(per):
    r = froc(per)
    return {str(k): r[k] for k in (1, 2, 4, 8)} | {"cpm": r["cpm"]}


def run_eval(a):
    """Test po pacijentu; operativni pragovi SAMO sa validacije; bootstrap 10000 po pacijentu;
    rezultati po skenu u per_scan_<split>.json (da se CI moze ponoviti na CPU-u)."""
    out = Path(a.out); dev = torch.device(a.device)
    scans, nods = load_iso(); pid_of = dict(zip(scans.scan, scans.patient_id))
    thr_file = out / "thr_val.json"
    # Izbor checkpointa na CIJELOJ validaciji (152 skena), ne na 10 skenova iz treninga:
    # validacija tokom treninga je bucna (1 nodula = ~6% osjetljivosti), a early stop je mogao
    # zaustaviti trening prije faze niskog LR-a. Porede se best.pth i last.pth.
    if a.split == "test" and not thr_file.exists():
        ck0 = torch.load(out / "best.pth", map_location="cpu", weights_only=False)
        vn = ck0["split"]["val"]; cand = {"best.pth": ck0}
        if (out / "last.pth").exists():
            cl = torch.load(out / "last.pth", map_location="cpu", weights_only=False)
            if cl["epoch"] != ck0["epoch"]:
                cand["last.pth"] = {"model": cl["model"], "epoch": cl["epoch"], "split": ck0["split"]}
        best_name, info = None, {}
        for nm, c in cand.items():
            m = UNet3D(); m.load_state_dict(c["model"]); m.to(dev).eval(); t0 = time.time()
            vl, va, _ = run_split(m, vn, nods, dev, tta=not a.no_tta)
            info[nm] = {"epoch": c["epoch"], "val_froc_luna16": froc(vl), "val_froc_all": froc(va),
                        "fp1_luna16": op_threshold(vl, 1), "fp4_luna16": op_threshold(vl, 4),
                        "fp1_all": op_threshold(va, 1), "fp4_all": op_threshold(va, 4), "sec": round(time.time() - t0)}
            print(f"[VAL] {nm} epoha {c['epoch']}: CPM LUNA16 {info[nm]['val_froc_luna16']['cpm']:.4f}, "
                  f"svi {info[nm]['val_froc_all']['cpm']:.4f}"); sys.stdout.flush()
            if best_name is None or info[nm]["val_froc_luna16"]["cpm"] > info[best_name]["val_froc_luna16"]["cpm"]:
                best_name = nm
        thr = dict(info[best_name]); thr["chosen"] = best_name; thr["compared"] = info; thr["val_scans"] = len(vn)
        thr_file.write_text(json.dumps(thr, indent=1, default=str))
    chosen = json.loads(thr_file.read_text()).get("chosen", "best.pth") if thr_file.exists() else "best.pth"
    ck = torch.load(out / chosen, map_location="cpu", weights_only=False)
    if "split" not in ck:
        ck["split"] = torch.load(out / "best.pth", map_location="cpu", weights_only=False)["split"]
    model = UNet3D(); model.load_state_dict(ck["model"]); model.to(dev).eval()
    print(f"[EVAL] checkpoint {chosen}, epoha {ck['epoch']}"); sys.stdout.flush()
    # curenje: nijedan pacijent u dva skupa
    ps = {k: {pid_of[s] for s in v} for k, v in ck["split"].items()}
    leak = {"train&val": len(ps["train"] & ps["val"]), "train&test": len(ps["train"] & ps["test"]),
            "val&test": len(ps["val"] & ps["test"])}
    names = ck["split"][a.split]
    tab = scans.set_index("scan").loc[names]
    t0 = time.time(); cands = {}
    pl, pa, dice = run_split(model, names, nods, dev, tta=not a.no_tta, dice=True, cands_out=cands)
    pids = [pid_of[s] for s in names]
    thin = [i for i, s in enumerate(names) if tab.loc[s, "slice_thickness"] <= 2.5]
    n_nod = nods.groupby("scan").size()
    clean = [i for i, s in enumerate(names) if n_nod.get(s, 0) == 0]
    res = {"split": a.split, "checkpoint": chosen, "epoch": ck["epoch"], "tta": not a.no_tta, "scans": len(names),
           "patients": len(set(pids)), "leakage_patients": leak,
           "targets_luna16": sum(t for _, t in pl), "targets_all": sum(t for _, t in pa),
           "clean_scans(no annotated nodule)": len(clean),
           "luna16": froc(pl), "all_lidc_nodules": froc(pa),
           "luna16_like(thickness<=2.5mm)": froc([pl[i] for i in thin]),
           "voxel_dice_global@0.5": dice, "bootstrap": "10000, klaster = pacijent"}
    res["luna16_ci95"] = boot(pl, pids, froc_small)
    res["all_lidc_ci95"] = boot(pa, pids, froc_small)
    if thr_file.exists() and a.split == "test":
        thr = json.loads(thr_file.read_text())
        op = {}
        for name, per, key in (("luna16", pl, "luna16"), ("all", pa, "all")):
            for f in (1, 4):
                t = thr[f"fp{f}_{key}"]
                sens, fpr = at_threshold(per, t)
                cl = at_threshold([per[i] for i in clean], t)[1] if clean else None
                ci = boot(per, pids, lambda pp, t=t: dict(zip(("sens", "fp_per_scan"), at_threshold(pp, t))))
                op[f"{name}@val_thr_{f}FP"] = {"thr": t, "sens": sens, "sens_ci95": ci["sens"],
                                               "fp_per_scan": fpr, "fp_per_scan_ci95": ci["fp_per_scan"],
                                               "fp_per_clean_scan": cl}
        res["operating_points(thr from val)"] = op
    res["sec"] = round(time.time() - t0)
    print(json.dumps(res, indent=1, default=str))
    (out / f"eval_{a.split}.json").write_text(json.dumps(res, indent=1, default=str))
    per_scan = [{"scan": s, "patient": pid_of[s], "n_nodules": int(n_nod.get(s, 0)),
                 "n_targets_luna16": pl[i][1], "n_targets_all": pa[i][1],
                 "cands": [[round(c[0], 5), pl[i][0][j][1], pl[i][0][j][2], pa[i][0][j][1], pa[i][0][j][2],
                            round(c[1], 1), round(c[2], 1), round(c[3], 1), c[4]] for j, c in enumerate(cands[s])]}
                for i, s in enumerate(names)]
    (out / f"per_scan_{a.split}.json").write_text(json.dumps(
        {"fields": ["score", "kind_luna16", "nodule_luna16", "kind_all", "nodule_all", "z", "y", "x", "vox"],
         "scans": per_scan}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--out", default="runs/det3d_v1")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--iters", type=int, default=250, help="iteracija po epohi")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--p-pos", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--val-scans", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--early-stop", type=int, default=4, help="u broju validacija")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--init", default="", help="pocetne tezine (npr. runs/det3d_v2/best.pth)")
    ap.add_argument("--hard-cands", default="", help="cands32_train.json detektora -> tvrdi negativi")
    ap.add_argument("--p-hard", type=float, default=0.0)
    ap.add_argument("--strong-aug", action="store_true")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else run_eval(a)
