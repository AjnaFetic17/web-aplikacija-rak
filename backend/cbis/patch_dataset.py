"""
patch_dataset.py
================
Trening na isjeccima iz mamografije u (skoro) punoj rezoluciji, i inferencija
kliznim prozorom preko cijele slike.

ZASTO
-----
Kad se cijela mamografija (4600x3000) smanji na 512x512, masa od ~50.000 px
postane ~600 px. Model je gleda kroz 8x smanjenje i ne vidi rub. Izmjereno na
cijeloj slici: Dice 0.52 na masama, plafon na ovoj kartici.

Ovdje se slika cuva na dugoj strani 2048 (lezija ~9.000 px), a model trenira
na isjeccima 512x512 iz nje. Lezija u isjecku zauzima ~3-4% umjesto 0.4% —
red velicine koji LIDC noduli imaju (1.9%), i na kojem UNet radi.

Ovo je pristup kojim objavljeni radovi na CBIS-DDSM-u dolaze do Dice 0.80.

UZORKOVANJE ISJECAKA (trening)
------------------------------
  p_lesion (0.7)  : centar isjecka je nasumicna tacka UNUTAR lezije, plus
                    pomak do pola isjecka — lezija nije uvijek u sredini, pa
                    model ne nauci "lezija je u centru"
  1 - p_lesion    : nasumican isjecak iz dojke (negativan primjer — model
                    mora nauciti i da NE oznacava zdravo tkivo)

Isjecak moze djelimicno izaci iz slike; tada se popuni nulama (pozadina).

VALIDACIJA
----------
Deterministicki: jedan isjecak centriran tacno na leziju, bez pomaka i bez
augmentacije. Tako je val metrika stabilna iz epohe u epohu.

TEST
----
Klizni prozor preko CIJELE slike (sliding_window_predict): prozor 512,
korak 256 (50% preklapanja), logiti se usrednje. Dice se racuna na cijeloj
slici — to je broj koji se poredi sa ranijim treninzima na cijeloj slici.

KLASIFIKACIJA
-------------
Na treningu: label slike, na svakom isjecku (i negativnom — model mora znati
da zdravo tkivo maligne dojke nije samo po sebi maligno... ali label je
slike, pa negativni isjecak nosi label slike. To je kompromis; alternativa
bi bila trenirati klasifikator samo na pozitivnim isjeccima. Za pocetak
uzimamo sve, sa mask-vodjenim poolingom koji ionako gleda gdje je lezija.)

Na testu: klasifikacija se uzima iz isjecka u kojem je segmentacija
najsigurnija da je nasla leziju — to je dvostepeni pristup "segmentiraj pa
klasificiraj izrezak", samo bez odvojene mreze.

MEMORIJA
--------
Slike se NE ucitavaju sve u RAM (1592 x 2048x1336 uint8 = 4.4 GB, izvodljivo,
ali cijeli CBIS bi bio 8.5 GB). Ucitavaju se po potrebi sa np.load(mmap_mode)
— OS kesira sto stane.
"""

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from datasets import Augmenter


# ============================================================================
# DATASET
# ============================================================================

class PatchDataset(Dataset):
    """
    Isjecci iz mamografija pripremljenih sa prepare_cbis.py --no-pad --uint8.

    Parametri
    ---------
    root        : folder sa images/ masks/ labels.npy metadata.csv
    patch       : velicina isjecka (kvadrat)
    mode        : "train" (nasumicni isjecci + augmentacija)
                  "val"   (jedan isjecak centriran na leziju, bez augmentacije)
    p_lesion    : udio isjecaka centriranih na leziju (ostalo nasumicno)
    abnormality : "all" | "mass" | "calc"
    indices     : podskup indeksa (za split); None = svi
    """

    name = "CBIS-patch"

    def __init__(self, root, patch=512, mode="train", p_lesion=0.7,
                 abnormality="all", indices=None, augmenter=None, seed=None,
                 verbose=True):
        self.root = Path(root)
        self.patch = int(patch)
        self.mode = mode
        self.p_lesion = float(p_lesion)
        self.val_negatives = True     # val: lezijski + nasumicni isjecak po slici
        self.augment = (mode == "train")
        self.augmenter = augmenter or Augmenter(rotate_deg=15.0, scale=0.10,
                                                shift=0.0, seed=seed)
        self.rng = np.random.default_rng(seed)

        labels_all = np.load(self.root / "labels.npy")
        meta = pd.read_csv(self.root / "metadata.csv")
        if "index" not in meta.columns:
            raise ValueError("metadata.csv nema kolonu 'index'")
        meta = meta.set_index("index")

        files = sorted(f for f in os.listdir(self.root / "images") if f.endswith(".npy"))
        recs = []
        for f in files:
            idx = int(Path(f).stem)
            if idx >= len(labels_all) or idx not in meta.index:
                continue
            lbl = int(labels_all[idx])
            if lbl == -1:
                continue
            row = meta.loc[idx]
            if abnormality != "all" and str(row.get("abnormality", "")).lower() != abnormality:
                continue
            recs.append({
                "idx": idx, "file": f, "label": lbl,
                "patient": str(row.get("patient_id", f"__{idx}")),
                "h": int(row.get("out_h", 0)), "w": int(row.get("out_w", 0)),
            })

        if indices is not None:
            keep = set(int(i) for i in indices)
            recs = [r for i, r in enumerate(recs) if i in keep]

        if not recs:
            raise RuntimeError(f"[PatchDataset] nijedan uzorak u {root}")

        self.recs = recs
        self.labels = np.array([r["label"] for r in recs], dtype=np.int64)
        self.groups = np.array([r["patient"] for r in recs])
        self.ids = [Path(r["file"]).stem for r in recs]

        # Bounding box lezije po slici — racuna se jednom, iz maske, i kesira.
        # Treba za centriranje isjecka; citanje maske je jeftino (uint8).
        self._bbox = {}

        if verbose:
            n_mal = int(self.labels.sum())
            print(f"[PATCH] {len(recs)} slika ({mode}), patch {patch}, "
                  f"p_lesion={p_lesion}, maligno {n_mal} / benigno {len(recs) - n_mal}")

    # --- pomocne ---------------------------------------------------------

    def _load(self, rec):
        img = np.load(self.root / "images" / rec["file"], mmap_mode="r")
        msk = np.load(self.root / "masks" / rec["file"], mmap_mode="r")
        return img, msk

    def _lesion_bbox(self, i, msk):
        if i not in self._bbox:
            ys, xs = np.where(np.asarray(msk) > 0)
            if len(ys) == 0:
                self._bbox[i] = None
            else:
                self._bbox[i] = (int(ys.min()), int(ys.max()),
                                 int(xs.min()), int(xs.max()), ys, xs)
        return self._bbox[i]

    def _crop(self, arr, cy, cx):
        """Isjecak P x P centriran na (cy, cx); izvan slike = 0."""
        P = self.patch
        h, w = arr.shape
        y0, x0 = cy - P // 2, cx - P // 2
        y1, x1 = y0 + P, x0 + P
        out = np.zeros((P, P), dtype=arr.dtype)
        sy0, sx0 = max(0, y0), max(0, x0)
        sy1, sx1 = min(h, y1), min(w, x1)
        if sy1 > sy0 and sx1 > sx0:
            out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = arr[sy0:sy1, sx0:sx1]
        return out

    def _pick_center(self, i, img, msk):
        h, w = img.shape
        P = self.patch
        bb = self._lesion_bbox(i, msk)

        if self.mode != "train":
            # val: tacno na centar lezije, bez pomaka
            if bb is None:
                return h // 2, w // 2
            return (bb[0] + bb[1]) // 2, (bb[2] + bb[3]) // 2

        if bb is not None and self.rng.random() < self.p_lesion:
            # nasumicna tacka UNUTAR lezije + pomak do P/2 u svakom smjeru,
            # ali tako da lezija ostane bar djelimicno u isjecku
            k = self.rng.integers(0, len(bb[4]))
            cy, cx = int(bb[4][k]), int(bb[5][k])
            cy += int(self.rng.integers(-P // 2 + 32, P // 2 - 32))
            cx += int(self.rng.integers(-P // 2 + 32, P // 2 - 32))
        else:
            # nasumicno iz dojke: uzmi tacku gdje slika nije nula
            for _ in range(20):
                cy = int(self.rng.integers(P // 4, max(P // 4 + 1, h - P // 4)))
                cx = int(self.rng.integers(P // 4, max(P // 4 + 1, w - P // 4)))
                if img[cy, cx] > 0:
                    break
        return int(np.clip(cy, 0, h - 1)), int(np.clip(cx, 0, w - 1))

    # --- Dataset API -------------------------------------------------------

    def __len__(self):
        # val sa negativima: svaka slika daje DVA isjecka — jedan na leziji,
        # jedan nasumican (deterministicki) — pa val odrazava i uslov "nema
        # lezije u kadru" koji je na testu vecinski.
        n = len(self.recs)
        return 2 * n if (self.mode == "val" and self.val_negatives) else n

    def __getitem__(self, i):
        n = len(self.recs)
        negative = self.mode == "val" and self.val_negatives and i >= n
        rec = self.recs[i % n]
        img, msk = self._load(rec)
        if negative:
            # deterministican nasumican isjecak: seed = indeks slike
            r = np.random.default_rng(1000 + (i % n))
            h, w = img.shape; P = self.patch
            for _ in range(20):
                cy = int(r.integers(P // 4, max(P // 4 + 1, h - P // 4)))
                cx = int(r.integers(P // 4, max(P // 4 + 1, w - P // 4)))
                if img[cy, cx] > 0:
                    break
        else:
            cy, cx = self._pick_center(i % n, img, msk)

        ip = self._crop(img, cy, cx).astype(np.float32)
        if img.dtype == np.uint8:
            ip /= 255.0
        mp = (self._crop(msk, cy, cx) > 0).astype(np.float32)

        if self.augment:
            ip, mp = self.augmenter(ip, mp)
        mp = (mp > 0.5).astype(np.float32)

        return (torch.from_numpy(ip[None]), torch.from_numpy(mp[None]),
                torch.tensor(float(rec["label"]), dtype=torch.float32))

    def class_counts(self):
        return int((self.labels == 0).sum()), int((self.labels == 1).sum())

    def pos_weight(self):
        b, m = self.class_counts()
        return float(b) / max(m, 1)

    def sample_weights(self):
        b, m = self.class_counts()
        n = len(self)
        w = np.where(self.labels == 1, n / (2.0 * max(m, 1)), n / (2.0 * max(b, 1)))
        return torch.tensor(w, dtype=torch.float32)

    def subset(self, indices, mode):
        """Novi PatchDataset nad podskupom, u zadanom modu (train/val)."""
        sub = PatchDataset.__new__(PatchDataset)
        sub.__dict__.update(self.__dict__)
        sub.recs = [self.recs[int(i)] for i in indices]
        sub.labels = np.array([r["label"] for r in sub.recs], dtype=np.int64)
        sub.groups = np.array([r["patient"] for r in sub.recs])
        sub.ids = [Path(r["file"]).stem for r in sub.recs]
        sub.mode = mode
        sub.augment = (mode == "train")
        sub.val_negatives = getattr(self, "val_negatives", True)
        sub._bbox = {}
        sub.rng = np.random.default_rng(None)
        sub.augmenter = Augmenter(rotate_deg=15.0, scale=0.10, shift=0.0, seed=None)
        return sub

    def summary(self):
        b, m = self.class_counts()
        print(f"\n{'=' * 58}")
        print(f"  {self.name} ({self.mode})  —  {len(self)} slika")
        print(f"{'=' * 58}")
        print(f"  Benigno (0)      : {b}")
        print(f"  Maligno (1)      : {m}")
        print(f"  pos_weight       : {self.pos_weight():.3f}")
        print(f"  Isjecak          : {self.patch}x{self.patch}")
        print(f"  p_lesion         : {self.p_lesion}")
        print(f"  Augmentacija     : {self.augment}")
        print(f"{'=' * 58}\n")


# ============================================================================
# KLIZNI PROZOR — inferencija na cijeloj slici
# ============================================================================

@torch.no_grad()
def sliding_window_predict(model, image, patch=512, stride=256, device="cuda",
                           amp_dtype=None, batch=8):
    """
    Segmentacija + klasifikacija cijele slike proizvoljnog oblika.

    image : (H, W) float32 [0,1] ili uint8

    Vraca
    -----
    seg_logits : (H, W) float32 — usrednjeni logiti preko preklapanja
    cls_logit  : float — iz prozora u kojem je segmentacija najsigurnija
    """
    img = np.asarray(image)
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    img = img.astype(np.float32)
    H, W = img.shape
    P = patch

    # Pozicije prozora — zadnji uvijek naslonjen na rub da nista ne ostane
    def positions(n):
        if n <= P:
            return [0]
        pos = list(range(0, n - P + 1, stride))
        if pos[-1] != n - P:
            pos.append(n - P)
        return pos

    ys, xs = positions(H), positions(W)

    # Ako je slika manja od prozora, dopuni nulama
    pad_h, pad_w = max(0, P - H), max(0, P - W)
    if pad_h or pad_w:
        img = np.pad(img, ((0, pad_h), (0, pad_w)))
    Hp, Wp = img.shape

    acc = np.zeros((Hp, Wp), np.float32)
    cnt = np.zeros((Hp, Wp), np.float32)
    best_cls, best_conf = 0.0, -1.0

    model.eval()
    tiles, coords = [], []
    use_amp = amp_dtype is not None

    def flush():
        nonlocal best_cls, best_conf
        if not tiles:
            return
        x = torch.from_numpy(np.stack(tiles)[:, None]).to(device)
        with torch.autocast(device_type="cuda", dtype=amp_dtype or torch.float32,
                            enabled=use_amp and device != "cpu"):
            s, c = model(x)
        s = s.float().cpu().numpy()[:, 0]
        c = c.float().cpu().numpy().reshape(-1)
        for k, (y, xx) in enumerate(coords):
            acc[y:y + P, xx:xx + P] += s[k]
            cnt[y:y + P, xx:xx + P] += 1.0
            conf = float(s[k].max())          # koliko je siguran da tu ima lezije
            if conf > best_conf:
                best_conf, best_cls = conf, float(c[k])
        tiles.clear(); coords.clear()

    for y in ys:
        for xx in xs:
            tiles.append(img[y:y + P, xx:xx + P])
            coords.append((y, xx))
            if len(tiles) >= batch:
                flush()
    flush()

    seg = acc / np.maximum(cnt, 1.0)
    return seg[:H, :W], best_cls


# Prag segmentacije za klinicku upotrebu, biran na VALIDACIJI (cijele slike,
# klizni prozor + TTA) za patch_mass_cosema; na testu Dice 0.505, promasaj 18%.
CLINICAL_SEG_THRESHOLD = 0.85


@torch.no_grad()
def predict_tta(model, image, patch=512, stride=256, device="cuda", amp_dtype=None,
                batch=8, flips=((), (1,), (0,), (0, 1))):
    """
    sliding_window_predict usrednjen preko flipova (TTA). Logiti se vrate u
    originalnu orijentaciju pa usrednje; klasifikacijski logit se takodje usrednji.

    Na CBIS mass testu: Dice +0.03, AUC +0.01 u odnosu na jedan prolaz, bez
    treninga. Cijena: len(flips) puta sporije.

    Vraca (seg_logits (H, W), cls_logit). Maska: sigmoid(seg) > CLINICAL_SEG_THRESHOLD.
    """
    img = np.asarray(image)
    segs, clss = [], []
    for f in flips:
        x = np.flip(img, f).copy() if f else img
        s, c = sliding_window_predict(model, x, patch, stride, device, amp_dtype, batch)
        segs.append(np.flip(s, f) if f else s)
        clss.append(c)
    return np.mean(segs, axis=0).astype(np.float32), float(np.mean(clss))


# ============================================================================
# SELF-TEST  ->  python patch_dataset.py
# ============================================================================

if __name__ == "__main__":
    import tempfile, shutil
    print("=== Test patch_dataset.py ===\n")
    tmp = Path(tempfile.mkdtemp())
    try:
        (tmp / "images").mkdir(); (tmp / "masks").mkdir()
        rng = np.random.default_rng(0)
        rows, labels = [], []
        for i in range(6):
            h, w = 1400 + i * 50, 900 + i * 30
            img = (rng.random((h, w)) * 120 + 60).astype(np.uint8)
            img[:, : w // 6] = 0                       # crna pozadina lijevo
            msk = np.zeros((h, w), np.uint8)
            cy, cx = rng.integers(300, h - 300), rng.integers(300, w - 300)
            cv2.circle(msk, (int(cx), int(cy)), 40 + i * 5, 1, -1)
            np.save(tmp / "images" / f"{i:05d}.npy", img)
            np.save(tmp / "masks" / f"{i:05d}.npy", msk)
            labels.append(i % 2)
            rows.append({"index": i, "file": f"{i:05d}.npy", "patient_id": f"P{i // 2}",
                         "abnormality": "mass", "out_h": h, "out_w": w})
        np.save(tmp / "labels.npy", np.array(labels))
        pd.DataFrame(rows).to_csv(tmp / "metadata.csv", index=False)

        ds = PatchDataset(tmp, patch=512, mode="train", seed=0)
        ds.summary()

        # oblik i tip
        x, m, l = ds[0]
        assert x.shape == (1, 512, 512) and m.shape == (1, 512, 512)
        assert 0 <= x.min() and x.max() <= 1.0
        print(f"isjecak {tuple(x.shape)}, [{x.min():.2f},{x.max():.2f}], label {l.item()}  OK")

        # lezijski isjecci sadrze leziju
        ds.p_lesion = 1.0
        hits = sum(1 for _ in range(20) if ds[1][1].sum() > 0)
        print(f"p_lesion=1.0: lezija u isjecku {hits}/20 puta")
        assert hits >= 18, "lezijski isjecak mora sadrzati leziju"

        # negativni isjecci uglavnom ne
        ds.p_lesion = 0.0
        hits = sum(1 for _ in range(20) if ds[1][1].sum() > 0)
        print(f"p_lesion=0.0: lezija u isjecku {hits}/20 puta (ocekivano rijetko)")

        # val je deterministican
        vd = ds.subset(range(len(ds)), "val")
        assert len(vd) == 2 * len(ds), "val mora imati lezijski + negativni isjecak po slici"
        neg_hits = sum(1 for k in range(len(ds), 2 * len(ds)) if vd[k][1].sum() > 0)
        print(f"val negativni isjecci: {len(ds)} komada, lezija u {neg_hits} (ocekivano malo)")
        a, _, _ = vd[2]; b, _, _ = vd[2]
        assert torch.equal(a, b), "val isjecak mora biti deterministican"
        assert vd[2][1].sum() > 0, "val isjecak mora biti na leziji"
        print("val: deterministican, centriran na leziju  OK")

        # rub: isjecak koji izlazi iz slike se popuni nulama
        img, msk = ds._load(ds.recs[0])
        c = ds._crop(np.asarray(img), 10, 10)
        assert c.shape == (512, 512) and c[0, 0] == 0
        print("rub: isjecak izvan slike popunjen nulama  OK")

        # klizni prozor, CPU, sa dummy modelom
        class Dummy(torch.nn.Module):
            def forward(self, x):
                return x * 2 - 1, x.mean(dim=(1, 2, 3))
        full = np.asarray(img)
        seg, cls = sliding_window_predict(Dummy(), full, patch=512, stride=256,
                                          device="cpu", batch=4)
        assert seg.shape == full.shape, f"{seg.shape} vs {full.shape}"
        exp = full.astype(np.float32) / 255.0 * 2 - 1
        err = np.abs(seg - exp).max()
        print(f"klizni prozor: izlaz {seg.shape} == slika, max greska usrednjavanja {err:.5f}  OK")
        assert err < 1e-4, "usrednjavanje preklapanja mora biti tacno"

        # TTA: dummy je ekvivarijantan na flip, pa TTA mora dati isto
        seg_t, _ = predict_tta(Dummy(), full, patch=512, stride=256, device="cpu", batch=4)
        assert np.abs(seg_t - seg).max() < 1e-4, "TTA mora vratiti flip u original"
        print("TTA: flipovi vraceni u originalnu orijentaciju  OK")

        # sample_weights / groups za split
        from datasets import stratified_split
        tr, va, te = stratified_split(ds.labels, 0.2, 0.2, 0, groups=ds.groups)
        assert not (set(ds.groups[tr]) & set(ds.groups[te]))
        print(f"split po pacijentu: train {len(tr)} val {len(va)} test {len(te)}, curenje 0  OK")

        print("\n=== SVI TESTOVI PATCH DATASETA PROSLI ===")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
