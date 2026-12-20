"""
malig_2d.py — B/M pluca v3 za 2D CT isjecak i PNG presjek (2026-10-11; predregistrovano prije rezultata)
=======================================================================================================
Vlasnica: "nek se to prenese i na 2D i na png". Isto kao 3D v3 (malig_3d.py, usvojen: 0.880 na nadjenim CT nodulima):
  - NOVI isjecci iz LIDC_Full2026 volumena, oznaka iz nodules.csv (mal_median_high; ista definicija kao test)
  - okvir iz anotacije (y0..y1, x0..x1) + 33 px, svaki presjek nodula z0..z1
      ct : 3 presjeka (z-1, z, z+1), HU prozor kao train_lidc.window
      png: jedan presjek, train_lidc_png.png_like (trening: nasumicna PNG simulacija; val/test: standardni prozor)
  - trening SAMO noduli sa >= 3 citaca, train pacijenti CT sistema (det3d_v3 split)
  - model: ResNet34 (ImageNet) klasifikator, isjecak na platnu 192 (train_lidc.place, bez skaliranja), pomak +-24 px,
    flip, rot90, intenzitet; 50 % maligni; izbor epohe: val AUC (>= 3 citaca, gt okvir; ct prosjek po presjecima)
  - test na NADJENIM nodulima (iste detekcije kao nodule_bm): okvir box_det iz 1. prolaza v2; ct: presjeci po pravilu
    "sphere" iz nodule_bm v2; png: taj presjek
  - kombinacija, izbor na VAL (svi jasni val noduli, gt):
      ct : (a) samo 2D v3, (b) prosjek z(3D v3) i z(2D v3)          (ref sistema: 3D v3, 0.880)
      png: (a) samo PNG v3, (b) prosjek z(PNG v2) i z(PNG v3)        (ref: PNG v2, 0.686)
  - usvajanje: AUC det > ref i donja granica CI uparene razlike > -0.02
  -> runs/nodule_bm/ct_test_v4.json, png_test_v3.json; sazetak: nodule_bm.py summary --tag _v4 (ct) / png_v3

  python -B malig_2d.py train --kind ct|png
  python -B malig_2d.py test  --kind ct|png
"""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
H = Path(__file__).parent
sys.path.insert(0, str(H))
import train_lidc as L             # noqa: E402
FULL = Path("D:/Ajna/LIDC_Full2026")
OUT = H / "runs" / "malig2d"
SPLIT = H / "runs" / "det3d_v3" / "split.json"
PAD = 33
V4 = False        # v4 (11.10., poslije v3): trening sa nasumicnom marginom U(20,81), val/test FIKSNI isjecak 162x162 oko centra
FIX, ZK = 162, 2  # v4: strana fiksnog isjecka; CT presjeci z-2..z+2


def fixed_box(cy, cx):
    return (int(round(cy)) - FIX // 2, int(round(cy)) + FIX // 2, int(round(cx)) - FIX // 2, int(round(cx)) + FIX // 2)
_M = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]; _S = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def nod_table(names, min_readers):
    N = pd.read_csv(FULL / "nodules.csv")
    N = N[N.scan.isin(names) & (N.mal_median_high != 3) & (N.n_readers >= min_readers)].copy()
    N["y"] = (N.mal_median_high >= 4).astype(int); return N.reset_index(drop=True)


def slice_img(vol, z, kind, rng=None):
    nz = vol.shape[0]
    if kind == "ct":
        return np.stack([L.window(np.asarray(vol[min(max(z + d, 0), nz - 1)], np.float32)) for d in (-1, 0, 1)])
    import train_lidc_png as T
    return T.png_like(np.asarray(vol[min(max(z, 0), nz - 1)], np.float32), rng)[None]


def crop_box_img(img, box):
    y0, y1, x0, x1 = [int(v) for v in box]; Hh, Ww = img.shape[-2:]
    return img[..., max(0, y0):min(Hh, y1), max(0, x0):min(Ww, x1)]


def to_input(c, rng=None):
    dy = dx = 0
    if rng is not None:
        dy, dx = rng.integers(-24, 25, 2)
    X, _, _ = L.place(c.astype(np.float32), np.zeros(c.shape[1:], np.float32), int(dy), int(dx))
    if rng is not None:
        if rng.random() < 0.5: X = X[:, :, ::-1]
        if rng.random() < 0.5: X = X[:, ::-1]
        X = np.rot90(X, rng.integers(4), (1, 2)); X = np.clip(X * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05), 0, 1)
    if X.shape[0] == 1:
        X = np.repeat(X, 3, 0)
    return (np.ascontiguousarray(X) - _M) / _S


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, N, kind, n, v4=False):
        self.N, self.kind, self.n, self.v4 = N, kind, n, v4      # v4 kao atribut: Windows radnici ne vide globalni V4
        self.pos = np.nonzero(N.y.values == 1)[0]; self.neg = np.nonzero(N.y.values == 0)[0]

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        rng = np.random.default_rng((k * 7919 + int(time.time() * 1e6)) % 2**32)
        i = self.pos[rng.integers(len(self.pos))] if rng.random() < 0.5 else self.neg[rng.integers(len(self.neg))]
        r = self.N.iloc[i]; vol = np.load(FULL / "vol" / f"{r.scan}.npy", mmap_mode="r")
        z = int(rng.integers(int(r.z0), int(r.z1) + 1))
        img = slice_img(vol, z, self.kind, rng if self.kind == "png" else None)
        pad = int(rng.integers(20, 82)) if self.v4 else PAD
        c = crop_box_img(img, (r.y0 - pad, r.y1 + 1 + pad, r.x0 - pad, r.x1 + 1 + pad))
        return torch.from_numpy(to_input(c, rng)).float(), torch.tensor(float(r.y))


def build():
    import torch.nn as nn
    import torchvision.models as tvm
    m = tvm.resnet34(weights="IMAGENET1K_V1"); m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 1)); return m


@torch.no_grad()
def logit_of(m, crops, dev):
    X = torch.from_numpy(np.stack([to_input(c) for c in crops])).float().to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        a = m(X)[:, 0].float(); b = m(X.flip(3))[:, 0].float()
    return float(((a + b) / 2).mean().cpu())


def gt_score(m, N, kind, dev):
    """Po nodulu: ct = prosjek logita po svim presjecima z0..z1 (gt okvir); png = centralni presjek."""
    m.eval(); out = []
    for s, g in N.groupby("scan", sort=False):
        vol = np.load(FULL / "vol" / f"{s}.npy", mmap_mode="r")
        for r in g.itertuples():
            box = (r.y0 - PAD, r.y1 + 1 + PAD, r.x0 - PAD, r.x1 + 1 + PAD)
            zs = range(int(r.z0), int(r.z1) + 1) if kind == "ct" else [int(round(r.cz))]
            if V4:
                box = fixed_box(r.cy, r.cx); cz = int(round(r.cz))
                zs = range(cz - ZK, cz + ZK + 1) if kind == "ct" else [cz]
            out.append((r.Index, logit_of(m, [crop_box_img(slice_img(vol, z, kind), box) for z in zs], dev)))
    o = dict(out); return np.array([o[i] for i in N.index])


def cmd_train(a):
    from sklearn.metrics import roc_auc_score
    OUT.mkdir(parents=True, exist_ok=True); dev = torch.device(a.device); torch.manual_seed(a.seed)
    sp = json.loads(SPLIT.read_text()); tr = nod_table(sp["train"], 3); va = nod_table(sp["val"], 3)
    print(f"[MAL2D {a.kind}] train {len(tr)} (mal {int(tr.y.sum())}), val {len(va)}", flush=True)
    dl = torch.utils.data.DataLoader(TrainSet(tr, a.kind, a.iters * a.bs, V4), a.bs, num_workers=a.workers, drop_last=True)
    m = build().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs); best, bad = -1, 0
    for ep in range(1, a.epochs + 1):
        m.train(); t1 = time.time(); tl = []
        for X, y in dl:
            X, y = X.to(dev), y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg = m(X)[:, 0]
            loss = F.binary_cross_entropy_with_logits(lg.float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tl.append(loss.item())
        sched.step(); auc = roc_auc_score(va.y, gt_score(m, va, a.kind, dev)); mark = ""
        if auc > best:
            best, bad, mark = auc, 0, " *"; torch.save({"model": m.state_dict(), "epoch": ep, "val_auc": auc, "v4": V4}, OUT / f"{a.kind}{a.out_tag}_best.pth")
        else:
            bad += 1
        print(f"ep {ep:3d} loss {np.mean(tl):.4f} | val AUC (>= 3 citaca, gt) {auc:.4f} | {time.time() - t1:.0f}s{mark}", flush=True)
        if bad >= a.early_stop:
            print("EARLY STOP"); break
    print(f"MAL2D {a.kind} TRENING GOTOV, best val AUC", round(best, 4))


def cmd_test(a):
    from sklearn.metrics import roc_auc_score, roc_curve
    import nodule_bm as NB
    dev = torch.device(a.device); ck = torch.load(OUT / f"{a.kind}{a.out_tag}_best.pth", map_location="cpu", weights_only=False)
    m = build(); m.load_state_dict(ck["model"]); m.to(dev).eval()
    sp = json.loads(SPLIT.read_text()); va = nod_table(sp["val"], 1); va["l_new"] = gt_score(m, va, a.kind, dev)
    # referentni logit na val (gt): ct = 3D v3 (malig_3d), png = PNG v2 isjecak (nodule_bm postupak, centralni presjek)
    if a.kind == "ct":
        import malig_3d as M3
        from fpr_3d import FPRNet
        c3 = torch.load(M3.OUT / "best.pth", map_location="cpu", weights_only=False); m3 = FPRNet(); m3.load_state_dict(c3["model"]); m3.to(dev)
        iso = pd.read_csv(M3.T.ISO / "nodules.csv").set_index(["scan", "nodule"])
        va["l_ref"] = M3.score(m3, [(r.scan, iso.loc[(r.scan, r.nodule)].cz, iso.loc[(r.scan, r.nodule)].cy, iso.loc[(r.scan, r.nodule)].cx, 0)
                                    for r in va.itertuples()], dev)
        src, dst, ref_key = H / "runs/nodule_bm/ct_test_v3.json", H / f"runs/nodule_bm/ct_test{'_v5' if V4 else '_v4'}.json", "logit3d"
    else:
        pm, _, _ = NB.load_crop_model("lidc_png_1ch", dev); import train_lidc_png as T; lr = []
        for r in va.itertuples():
            v = {"scan": r.scan, "z": int(round(r.cz))}; img = T.load_slice(v, "std")[None]
            lr.append(NB.score_point(pm, lambda zz: img, 1, 0, int(round(r.cy)), int(round(r.cx)), dev, False)[0])
        va["l_ref"] = lr; src, dst, ref_key = H / "runs/nodule_bm/png_test.json", H / f"runs/nodule_bm/png_test{'_v4' if V4 else '_v3'}.json", None
    mr, sr, mn, sn = va.l_ref.mean(), va.l_ref.std(), va.l_new.mean(), va.l_new.std()
    comb = {"a_samo_novi": lambda ln, lr_: ln, "b_prosjek_z": lambda ln, lr_: ((ln - mn) / sn + (lr_ - mr) / sr) / 2}
    val_auc = {k: roc_auc_score(va.y, f(va.l_new.values, va.l_ref.values)) for k, f in comb.items()}
    val_auc["ref"] = roc_auc_score(va.y, va.l_ref); pick = max(comb, key=lambda k: val_auc[k])
    sv = comb[pick](va.l_new.values, va.l_ref.values); fpr, tpr, th = roc_curve(va.y, sv)
    t_y, t_s = float(th[np.argmax(tpr - fpr)]), float(th[np.argmax(tpr >= 0.90)])
    J = json.loads(src.read_text()); fs = pd.read_csv(FULL / "scans.csv").set_index("scan")
    N = pd.read_csv(FULL / "nodules.csv").set_index(["scan", "nodule"]); rows = []
    for r in J["rows"]:
        box = r["box_det"]
        if V4:
            box = fixed_box(*(r["zyx"][1:] if a.kind == "ct" else r["yx"]))
        if a.kind == "ct":
            vol = np.load(FULL / "vol" / f"{r['scan']}.npy", mmap_mode="r"); z = r["zyx"][0]; ps, ss = float(fs.loc[r["scan"], "pixel_spacing"]), float(fs.loc[r["scan"], "slice_spacing"])
            k = ZK if V4 else min(int(round(max(box[1] - box[0] - 2 * PAD, box[3] - box[2] - 2 * PAD) * ps / 2.0 / ss)), 15)
            ln = logit_of(m, [crop_box_img(slice_img(vol, zz, "ct"), box) for zz in range(max(0, z - k), min(vol.shape[0], z + k + 1))], dev)
            lr_ = r[f"{ref_key}_det"]
        else:
            import train_lidc_png as T
            img = T.load_slice({"scan": r["scan"], "z": r["z"]}, "std")[None]; ln = logit_of(m, [crop_box_img(img, box)], dev); lr_ = r["logit_det"]
        o = dict(r); o["logit_new_det"] = ln; o["logit_det"] = float(comb[pick](ln, lr_))
        if r.get("kind") == "tp" and r.get("y") in (0, 1) and (r["scan"], int(r["nodule"])) in N.index:
            g = N.loc[(r["scan"], int(r["nodule"]))]; gbox = (g.y0 - PAD, g.y1 + 1 + PAD, g.x0 - PAD, g.x1 + 1 + PAD)
            gzs = range(int(g.z0), int(g.z1) + 1)
            if V4:
                gbox = fixed_box(g.cy, g.cx); gzs = range(int(round(g.cz)) - ZK, int(round(g.cz)) + ZK + 1)
            if a.kind == "ct":
                lng = logit_of(m, [crop_box_img(slice_img(vol, zz, "ct"), gbox) for zz in gzs], dev); lrg = r.get(f"{ref_key}_gt")
            else:
                lng = logit_of(m, [crop_box_img(img, gbox)], dev); lrg = r.get("logit_gt")
            if lrg is not None:
                o["logit_new_gt"] = lng; o["logit_gt"] = float(comb[pick](lng, lrg))
        rows.append(o)
    out = {**{k: v for k, v in J.items() if k != "rows"}, "model": f"malig2d {a.kind} ({pick}) epoha {ck['epoch']}",
           "thr_mal(val)": {"youden": t_y, "s90": t_s}, "izbor(val)": pick, "val_auc": val_auc, "rows": rows}
    dst.write_text(json.dumps(out, default=str)); print("izbor", pick, val_auc); print(f"MAL2D {a.kind} TEST GOTOV", len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "test"]); ap.add_argument("--kind", choices=["ct", "png"], required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--iters", type=int, default=300); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--early-stop", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--v4", action="store_true", help="nasumicna margina u treningu + fiksni isjecak 162 na val/testu")
    a = ap.parse_args()
    V4 = a.v4; a.out_tag = "_v4" if V4 else ""
    {"train": cmd_train, "test": cmd_test}[a.cmd](a)
