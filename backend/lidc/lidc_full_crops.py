"""
lidc_full_crops.py — LIDC isjecci za MIX v3 iz LIDC_Full2026 (isti skenovi, maske i oznake kao test B/M) (2026-10-12)
====================================================================================================================
Vlasnica: "i pluca i dojka u mix daju B i M i imaju visoku tacnost i segmentacija i klasifikacija".
Isto sto je B/M 2D podiglo na 0.87-0.91 (malig_2d v4), ali sa segmentacijom (MIX je seg + cls UNet, 1 kanal):
  - presjeci svakog nodula z0..z1 iz LIDC_Full2026/vol (HU, prozor train_lidc.window)
  - maska segmentacije = (mask > 0): svi noduli u isjecku (konsenzus >= 50 %, prepare_lidc_full.py)
  - oznaka klasifikacije: mal_median_high >= 4 -> 1, <= 2 -> 0 SAMO za nodule sa >= 3 citaca (kao malig_2d / malig_3d);
    ostali -1 = uce samo segmentaciju (SegClsLoss ignorise y < 0)
  - uzorkovanje: 60 % iz nodula sa oznakom (pola malignih, pola benignih), 40 % iz svih nodula
  - trening: okvir iz anotacije + nasumicna margina U(20, 81) px, pomak +-24, flip, rot90, intenzitet (kao train_lidc)
  - val/test: FIKSNI isjecak 162 x 162 oko centra (kao primjena oko tacke detektora, malig_2d v4)
      segmentacija: svi presjeci z0..z1;  B/M: presjeci cz-2..cz+2 (ZK = 2, isto kao malig_2d v4), flip TTA
  - split = CT sistem (runs/det3d_v3/split.json, po pacijentu)
  - ch = 1 (MIX v3) ili 3 (MIX v4, 12.10. uvece: presjeci z-1, z, z+1 kao malig_2d / 2D v4); maska uvijek sa presjeka z
    (v3 kopija: lidc_full_crops_v3.py; ch=1 daje isto sto i ona)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

import train_lidc as L

FULL = Path("D:/Ajna/LIDC_Full2026")
SPLIT = Path(__file__).parent / "runs" / "det3d_v3" / "split.json"
FIX, ZK = 162, 2


def split():
    return json.loads(SPLIT.read_text())


def nodules(names):
    N = pd.read_csv(FULL / "nodules.csv"); N = N[N.scan.isin(names)].copy()
    clear = (N.mal_median_high != 3) & (N.n_readers >= 3)
    N["y"] = np.where(clear, (N.mal_median_high >= 4).astype(float), -1.0)
    return N.reset_index(drop=True)


def crop(arr, y0, y1, x0, x1):
    H, W = arr.shape[-2:]
    return arr[..., max(0, int(y0)):min(H, int(y1)), max(0, int(x0)):min(W, int(x1))]


def fixed(cy, cx):
    return (int(round(cy)) - FIX // 2, int(round(cy)) + FIX // 2, int(round(cx)) - FIX // 2, int(round(cx)) + FIX // 2)


def img(vol, z, box, ch=1):
    """Isjecak presjeka z (ch=1) ili z-1, z, z+1 (ch=3, rubni presjek se ponavlja), HU prozor -> (ch, h, w)."""
    nz = vol.shape[0]
    if ch == 1:
        return L.window(crop(np.asarray(vol[min(max(z, 0), nz - 1)], np.float32), *box))[None]
    return np.stack([L.window(crop(np.asarray(vol[min(max(z + d, 0), nz - 1)], np.float32), *box)) for d in (-1, 0, 1)])


class FullSet(torch.utils.data.Dataset):
    """Nasumican presjek nasumicnog nodula (vidi docstring za uzorkovanje); n = uzoraka po epohi."""

    def __init__(self, N, n, seed=0, ch=1):
        self.N, self.n, self.seed, self.ch = N, n, seed, ch       # ch kao atribut: Windows radnici ne vide globalne
        self.pos = np.nonzero(N.y.values == 1)[0]; self.neg = np.nonzero(N.y.values == 0)[0]

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        rng = np.random.default_rng([k, self.seed, int(np.random.randint(1 << 30))])
        u = rng.random()
        if u < 0.3:
            i = self.pos[rng.integers(len(self.pos))]
        elif u < 0.6:
            i = self.neg[rng.integers(len(self.neg))]
        else:
            i = int(rng.integers(len(self.N)))
        r = self.N.iloc[i]; z = int(rng.integers(int(r.z0), int(r.z1) + 1))
        vol = np.load(FULL / "vol" / f"{r.scan}.npy", mmap_mode="r"); msk = np.load(FULL / "mask" / f"{r.scan}.npy", mmap_mode="r")
        pad = int(rng.integers(20, 82)); box = (r.y0 - pad, r.y1 + 1 + pad, r.x0 - pad, r.x1 + 1 + pad)
        x = img(vol, z, box, self.ch)
        m = (crop(np.asarray(msk[z]), *box) > 0).astype(np.float32)
        dy, dx = rng.integers(-24, 25, 2)
        X, M, _ = L.place(x, m, int(dy), int(dx))
        if rng.random() < 0.5: X, M = X[:, :, ::-1], M[:, ::-1]
        if rng.random() < 0.5: X, M = X[:, ::-1], M[::-1]
        q = int(rng.integers(4)); X, M = np.rot90(X, q, (1, 2)), np.rot90(M, q)
        X = np.clip(X * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05), 0, 1)
        return (torch.from_numpy(np.ascontiguousarray(X)).float(), torch.from_numpy(np.ascontiguousarray(M))[None].float(),
                torch.tensor(float(r.y)))


@torch.no_grad()
def predict_crops(model, crops, dev, bs=32):
    """crops: lista (1, h, w) u [0,1] -> (vjerovatnoce h x w, cls logiti); flip TTA (horizontalno), kao malig_2d.logit_of."""
    model.eval(); placed = [L.place(c, np.zeros(c.shape[1:], np.float32)) for c in crops]; probs, logits = [], []
    for b in range(0, len(placed), bs):
        X = torch.from_numpy(np.stack([p[0] for p in placed[b:b + bs]])).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            s1, c1 = model(X); s2, c2 = model(X.flip(3))
        P = ((torch.sigmoid(s1.float()) + torch.sigmoid(s2.float().flip(3))) / 2)[:, 0].cpu().numpy()
        C = ((c1.float().reshape(-1) + c2.float().reshape(-1)) / 2).cpu().numpy()
        for j, (_, _, (ty, tx, hh, ww, sy, sx)) in enumerate(placed[b:b + bs]):
            c = crops[b + j]; full = np.zeros(c.shape[1:], np.float32)
            full[sy:sy + hh, sx:sx + ww] = P[j, ty:ty + hh, tx:tx + ww]; probs.append(full); logits.append(float(C[j]))
    return probs, logits


def _slices(vol, zs, box, ch=1):
    return [img(vol, z, box, ch) for z in zs]


THR = L.THR                                   # pragovi segmentacije 0.30..0.80 (kao train_lidc / compare_nodules)
K05 = int(np.argmin(np.abs(THR - 0.5)))


def nodule_records(model, N, dev, ch=1):
    """Po nodulu: S = [TP, FP, FN] za svaki prag THR (fiksni isjecak, svi presjeci z0..z1, maska > 0)
    i B/M logit (cz-2..cz+2, kao malig_2d v4)."""
    out = []
    for s, g in N.groupby("scan", sort=False):
        vol = np.load(FULL / "vol" / f"{s}.npy", mmap_mode="r"); msk = np.load(FULL / "mask" / f"{s}.npy", mmap_mode="r")
        for r in g.itertuples():
            box = fixed(r.cy, r.cx); zs = list(range(int(r.z0), int(r.z1) + 1)); cz = int(round(r.cz))
            probs, lg_all = predict_crops(model, _slices(vol, zs, box, ch), dev)
            S = np.zeros((len(THR), 3), np.int64)
            for p, z in zip(probs, zs):
                mk = crop(np.asarray(msk[z]), *box) > 0
                for k, t in enumerate(THR):
                    b = p > t; S[k] += [(b & mk).sum(), (b & ~mk).sum(), (~b & mk).sum()]
            _, lg5 = predict_crops(model, _slices(vol, range(cz - ZK, cz + ZK + 1), box, ch), dev)
            out.append({"scan": s, "patient": s[:14], "nodule": int(r.nodule), "y": float(r.y), "n_readers": int(r.n_readers),
                        "malignancy": int(r.mal_median_high), "diameter_mm": float(r.diameter_mm), "S": S.tolist(),
                        "logit": float(np.mean(lg5)), "logit_svi_presjeci": float(np.mean(lg_all))})
    return out


def summarize(recs, k=K05):
    from sklearn.metrics import roc_auc_score
    S = np.array([r["S"][k] for r in recs], float)
    nd = 2 * S[:, 0] / np.maximum(1, 2 * S[:, 0] + S[:, 1] + S[:, 2]); has = (S[:, 0] + S[:, 2]) > 0
    c = [r for r in recs if r["y"] >= 0]; y = np.array([r["y"] for r in c]); lg = np.array([r["logit"] for r in c])
    return {"dice_global": float(2 * S[:, 0].sum() / max(1, (2 * S[:, 0] + S[:, 1] + S[:, 2]).sum())),
            "dice_nodule_mean": float(nd[has].mean()), "miss_nodule": float((nd[has] < 0.01).mean()),
            "auc_nodule": float(roc_auc_score(y, lg)) if 0 < y.sum() < len(y) else float("nan"), "n": len(recs), "n_cls": len(c)}


def evaluate(model, N, dev, ch=1):
    return summarize(nodule_records(model, N, dev, ch))


def det_logits(model, rows, dev, ch=1):
    """B/M na nodulima koje nadje CT sistem (redovi ct_test_v3.json): fiksni isjecak 162 oko tacke detekcije,
    presjeci z-2..z+2 — isti postupak kao malig_2d v4 (logit_new_det u ct_test_v5.json)."""
    out, cache = [], {}
    for r in rows:
        if r["scan"] not in cache:
            cache = {r["scan"]: np.load(FULL / "vol" / f"{r['scan']}.npy", mmap_mode="r")}
        vol = cache[r["scan"]]; z, y, x = r["zyx"]
        zs = range(max(0, z - ZK), min(vol.shape[0], z + ZK + 1))
        out.append(float(np.mean(predict_crops(model, _slices(vol, zs, fixed(y, x), ch), dev)[1])))
    return out
