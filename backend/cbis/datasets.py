"""
datasets.py
===========
Jedinstveni dataset sloj za CBIS-DDSM (mamografija) i LIDC-IDRI (CT pluca).

Oba dataseta vracaju TACNO isti format, pa ista train.py i evaluate.py rade
na oba bez ijedne izmjene:

    image : torch.Tensor (1, S, S) float32 [0, 1]
    mask  : torch.Tensor (1, S, S) float32 {0, 1}
    label : torch.Tensor ()        float32 {0, 1}   0=benigno, 1=maligno

STRATIFIKOVANI SPLIT
--------------------
Stari kod je koristio torch.utils.data.random_split. Kod malog i nebalansiranog
dataseta (~600 slika) to zna dati validacijski skup sa npr. 70% malignih dok
train ima 45% — pa val metrike skacu bez veze sa stvarnim napretkom modela.
Ovdje je split stratifikovan po labeli i deterministican (seed), a indeksi se
snimaju uz model da se evaluacija moze tacno reprodukovati.

AUGMENTACIJA SAMO NA TRENINGU
-----------------------------
train i val dijele iste ucitane nizove u RAM-u (bez dupliranja memorije), ali
su to dva objekta: jedan sa augmentacijom, drugi bez. Stari kod je radio
random_split nad JEDNIM datasetom sa transform=True, pa se augmentacija
primjenjivala i na validaciju — zbog cega su val metrike bile suma.
"""

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from preprocessing import window_hu, as_hw


# ============================================================================
# AUGMENTACIJA
# ============================================================================

class Augmenter:
    """
    Augmentacije za medicinske slike. Geometrijske transformacije se primjenjuju
    IDENTICNO na sliku i masku, fotometrijske samo na sliku.

    Rotacija je ogranicena na +-15 stepeni umjesto rotacija za 90/180/270 kao
    u starom kodu. Kod mamografije orijentacija nosi informaciju (prsni zid je
    uvijek na jednoj strani); rotacija za 90 stepeni pravi anatomski nemogucu
    sliku i model trosi kapacitet na ucenje varijacija koje u testu nikad nece
    vidjeti.
    """

    def __init__(self, hflip=0.5, vflip=0.2, rotate_deg=15.0, scale=0.1,
                 shift=0.05, brightness=0.10, contrast=0.15, gamma=0.15,
                 seed=None):
        self.hflip = hflip
        self.vflip = vflip
        self.rotate_deg = rotate_deg
        self.scale = scale
        self.shift = shift
        self.brightness = brightness
        self.contrast = contrast
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)

    def __call__(self, img, mask):
        # --- geometrija (isto na oba) ---
        if self.rng.random() < self.hflip:
            img, mask = np.fliplr(img).copy(), np.fliplr(mask).copy()
        if self.rng.random() < self.vflip:
            img, mask = np.flipud(img).copy(), np.flipud(mask).copy()

        if self.rotate_deg > 0 or self.scale > 0 or self.shift > 0:
            h, w = img.shape[:2]          # radi i za HxWxC (visekanalni ulaz)
            angle = self.rng.uniform(-self.rotate_deg, self.rotate_deg)
            sc = 1.0 + self.rng.uniform(-self.scale, self.scale)
            tx = self.rng.uniform(-self.shift, self.shift) * w
            ty = self.rng.uniform(-self.shift, self.shift) * h

            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, sc)
            M[0, 2] += tx
            M[1, 2] += ty

            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            # Maska: warp kao float pa prag — cuva sitne lezije (isto kao u
            # preprocessingu, vidi BUG 4)
            mw = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            mask = (mw > 0.5).astype(np.float32)

        # --- fotometrija (samo slika) ---
        if self.brightness > 0:
            img = img + self.rng.uniform(-self.brightness, self.brightness)
        if self.contrast > 0:
            img = img * (1.0 + self.rng.uniform(-self.contrast, self.contrast))
        img = np.clip(img, 0.0, 1.0)
        if self.gamma > 0:
            g = 1.0 + self.rng.uniform(-self.gamma, self.gamma)
            img = np.power(img, g, dtype=np.float32)

        return img.astype(np.float32), mask.astype(np.float32)


# ============================================================================
# ZAJEDNICKA BAZA
# ============================================================================

class SegClsDataset(Dataset):
    """
    Baza: drzi slike/maske/labele u nizovima i servira ih u jedinstvenom formatu.
    CBIS i LIDC loaderi popunjavaju nizove i pozivaju _finalize().
    """

    name = "base"

    def __init__(self, target_size=256, augment=False, augmenter=None):
        # (H, W) — nekvadratni kadar stedi padding kad je domen jednog odnosa
        # stranica (CBIS 0.6). Za mix domena razlicitih odnosa koristi kvadrat.
        self.target_hw = as_hw(target_size)
        self.target_size = self.target_hw[0]
        self.augment = bool(augment)
        self.augmenter = augmenter or Augmenter()
        self.images = None      # (N, H, W) float32 [0,1]
        self.masks = None       # (N, H, W) float32 {0,1}
        self.labels = None      # (N,) int64
        self.ids = []           # citljivi identifikatori za izvjestaje
        self.groups = None      # (N,) npr. patient_id — sprjecava curenje kroz split

    @staticmethod
    def _resize_pair(img, mask, size):
        """Smanji sliku i masku na (H, W), cuvajuci sitne lezije."""
        th, tw = as_hw(size)
        if img.shape[0] == th and img.shape[1] == tw:
            return img, mask
        interp = cv2.INTER_AREA if img.shape[0] > th else cv2.INTER_LINEAR
        img_r = cv2.resize(img, (tw, th), interpolation=interp)
        mf = cv2.resize(mask, (tw, th), interpolation=interp)
        m = (mf > 0.5).astype(np.float32)
        if mf.max() > 0 and m.sum() == 0:      # spasi sitnu leziju (BUG 4)
            m = (mf > 0).astype(np.float32)
        return img_r, m

    def _finalize(self, images, masks, labels, ids=None):
        # Smanjivanje na target_size se radi JEDNOM ovdje, ne pri svakom
        # __getitem__. Kod 3100 slika i 60 epoha to je 186.000 nepotrebnih
        # resize-ova po prolazu — CPU bi postao usko grlo umjesto GPU-a.
        # Uz to, cuvanje u 512x512 trosi 4x vise RAM-a (6.5 GB umjesto 1.6 GB).
        S = self.target_hw
        resized = [self._resize_pair(np.asarray(i, np.float32),
                                     np.asarray(m, np.float32), S)
                   for i, m in zip(images, masks)]

        self.images = np.ascontiguousarray(
            np.stack([r[0] for r in resized]).astype(np.float32))
        self.masks = np.ascontiguousarray(
            np.stack([r[1] for r in resized]).astype(np.float32))
        self.labels = np.asarray(labels, dtype=np.int64)
        self.ids = ids if ids is not None else [str(i) for i in range(len(labels))]

        assert len(self.images) == len(self.masks) == len(self.labels), \
            "broj slika, maski i labela se ne poklapa"

        empty = int((self.masks.reshape(len(self.labels), -1).sum(1) == 0).sum())
        if empty:
            print(f"[{self.name}] UPOZORENJE: {empty} maski je prazno nakon "
                  f"smanjivanja na {S[0]}x{S[1]}")

    def __len__(self):
        return 0 if self.labels is None else len(self.labels)

    def __getitem__(self, idx):
        # Vec su u target_size — smanjivanje je odradjeno u _finalize()
        img = self.images[idx].copy()
        mask = self.masks[idx].copy()

        if self.augment:
            img, mask = self.augmenter(img, mask)

        mask = (mask > 0.5).astype(np.float32)

        return (
            torch.from_numpy(img[None]),                        # (1, S, S)
            torch.from_numpy(mask[None]),                       # (1, S, S)
            torch.tensor(float(self.labels[idx]), dtype=torch.float32),
        )

    # --- statistike -------------------------------------------------------

    def class_counts(self):
        return int((self.labels == 0).sum()), int((self.labels == 1).sum())

    def pos_weight(self):
        """n_benigno / n_maligno — za BCEWithLogitsLoss."""
        n_ben, n_mal = self.class_counts()
        return float(n_ben) / max(n_mal, 1)

    def sample_weights(self):
        """Tezine po uzorku za WeightedRandomSampler (balansira klase u batchu)."""
        n_ben, n_mal = self.class_counts()
        w_ben = len(self) / (2.0 * max(n_ben, 1))
        w_mal = len(self) / (2.0 * max(n_mal, 1))
        return torch.tensor(
            np.where(self.labels == 1, w_mal, w_ben), dtype=torch.float32
        )

    def summary(self):
        n_ben, n_mal = self.class_counts()
        cov = float(self.masks.mean())
        empty = int((self.masks.reshape(len(self), -1).sum(1) == 0).sum())
        print(f"\n{'=' * 58}")
        print(f"  {self.name}  —  {len(self)} uzoraka")
        print(f"{'=' * 58}")
        print(f"  Benigno (0)      : {n_ben}")
        print(f"  Maligno (1)      : {n_mal}")
        print(f"  pos_weight       : {self.pos_weight():.3f}")
        print(f"  Velicina         : {self.target_hw[0]}x{self.target_hw[1]}")
        print(f"  Augmentacija     : {self.augment}")
        print(f"  Pokrivenost maske: {cov * 100:.3f}% piksela")
        print(f"  Prazne maske     : {empty}")
        print(f"  Opseg slika      : [{self.images.min():.3f}, {self.images.max():.3f}]")
        print(f"{'=' * 58}\n")

    def clone_view(self, augment):
        """
        Drugi pogled na ISTE podatke, sa drugom postavkom augmentacije.
        Nizovi se dijele (nema kopiranja RAM-a) — tako train ima augmentaciju,
        a val/test nemaju.
        """
        import copy
        other = copy.copy(self)
        other.augment = bool(augment)
        other.augmenter = Augmenter(seed=None) if augment else self.augmenter
        return other


# ============================================================================
# CBIS-DDSM
# ============================================================================

class CBISDataset(SegClsDataset):
    """
    Ucitava izlaz iz prepare_cbis.py:

        root/
            images/  00000.npy ...   float32 [0,1]
            masks/   00000.npy ...   uint8   {0,1}
            labels.npy               int   0=benigno, 1=maligno, -1=nepoznato
            metadata.csv             (opciono)

    Fajlovi se uparuju PO IMENU sa redom u labels.npy. Stari kod je radio
    sorted(os.listdir()) i slijepo vjerovao da je poredak isti kao u labels.npy;
    ako je ijedan fajl nedostajao, sve labele iza njega bi se pomjerile za jedno
    mjesto — tiho, bez greske. Ovdje ime fajla nosi indeks pa je uparivanje
    eksplicitno i provjereno.
    """

    name = "CBIS-DDSM"

    def __init__(self, root, target_size=256, augment=False,
                 exclude_unknown=True, augmenter=None, verbose=True,
                 abnormality="all"):
        super().__init__(target_size, augment, augmenter)
        root = Path(root)
        images_dir, masks_dir = root / "images", root / "masks"
        labels_path = root / "labels.npy"

        for p, what in [(images_dir, "images/"), (masks_dir, "masks/"),
                        (labels_path, "labels.npy")]:
            if not p.exists():
                raise FileNotFoundError(
                    f"[CBIS] Nedostaje {what} u {root}\n"
                    f"       Pokreni prvo:  python prepare_cbis.py --out {root}"
                )

        all_labels = np.load(labels_path)
        files = sorted(f for f in os.listdir(images_dir) if f.endswith(".npy"))

        # --- filter po tipu lezije (mass / calc) -------------------------
        abnormality = (abnormality or "all").lower()
        allowed = None
        if abnormality != "all":
            meta_path = root / "metadata.csv"
            if not meta_path.exists():
                raise FileNotFoundError(
                    f"[CBIS] --abnormality {abnormality} trazi metadata.csv, "
                    f"a nema ga u {root}")
            meta = pd.read_csv(meta_path)
            if "abnormality" not in meta.columns:
                raise ValueError(
                    f"[CBIS] metadata.csv nema kolonu 'abnormality' — "
                    f"ponovo pokreni prepare_cbis.py")
            allowed = set(meta.loc[meta["abnormality"].str.lower() == abnormality,
                                   "index"].astype(int).tolist())
            if not allowed:
                raise ValueError(
                    f"[CBIS] nijedan uzorak nije tipa '{abnormality}'. "
                    f"Dostupno: {sorted(meta['abnormality'].unique())}")
        self.abnormality = abnormality

        images, masks, labels, ids, groups = [], [], [], [], []
        skipped_unknown = skipped_missing = skipped_range = 0
        skipped_type = 0

        # patient_id po indeksu — bez toga split curi izmedju projekcija
        # iste dojke (LEFT_CC i LEFT_MLO su ista lezija iz drugog ugla)
        patient_of = {}
        meta_p = root / "metadata.csv"
        if meta_p.exists():
            _m = pd.read_csv(meta_p)
            if {"index", "patient_id"} <= set(_m.columns):
                patient_of = {int(r["index"]): str(r["patient_id"])
                              for _, r in _m.iterrows()}

        for fname in files:
            stem = Path(fname).stem
            try:
                idx = int(stem)                       # "00042" -> 42
            except ValueError:
                skipped_missing += 1
                continue
            if idx >= len(all_labels):
                skipped_range += 1
                continue
            if allowed is not None and idx not in allowed:
                skipped_type += 1
                continue

            lbl = int(all_labels[idx])
            if exclude_unknown and lbl == -1:
                skipped_unknown += 1
                continue

            mask_path = masks_dir / fname
            if not mask_path.exists():
                skipped_missing += 1
                continue

            images.append(np.load(images_dir / fname).astype(np.float32))
            masks.append((np.load(mask_path) > 0).astype(np.float32))
            labels.append(lbl)
            ids.append(stem)
            groups.append(patient_of.get(idx, f"__{idx}"))

        if not images:
            raise RuntimeError(f"[CBIS] Nijedan validan uzorak u {root}")

        self._finalize(images, masks, labels, ids)
        self.groups = np.asarray(groups) if groups else None

        meta_path = root / "metadata.csv"
        self.metadata = pd.read_csv(meta_path) if meta_path.exists() else None

        if verbose:
            tip = "" if abnormality == "all" else f"  [samo {abnormality.upper()}]"
            print(f"[CBIS] Ucitano {len(self)} uzoraka iz {root}{tip}")
            if skipped_type:
                print(f"       preskoceno (drugi tip lezije): {skipped_type}")
            if skipped_unknown:
                print(f"       preskoceno (nepoznata patologija): {skipped_unknown}")
            if skipped_missing:
                print(f"       preskoceno (nema maske / lose ime): {skipped_missing}")
            if skipped_range:
                print(f"       preskoceno (indeks van labels.npy): {skipped_range}")


# ============================================================================
# LIDC-IDRI
# ============================================================================

class LIDCDataset(SegClsDataset):
    """
    Ucitava LIDC-IDRI iz strukture koju pravi prepare_dataset.py:

        image_dir/LIDC-IDRI-0001/0001_NI000_slice000.npy
        mask_dir /LIDC-IDRI-0001/0001_MA000_slice000.npy
        meta_csv  -> patient_id, original_image, mask_image, is_clean, is_cancer

    CT je u Hounsfieldovim jedinicama pa ide HU windowing na [0,1]; mamografija
    je vec normalizovana u preprocessingu. Nakon toga su oba dataseta u istom
    opsegu i isti model radi na oba.
    """

    name = "LIDC-IDRI"

    def __init__(self, image_dir, mask_dir, meta_csv, target_size=256,
                 augment=False, hu_min=-1200.0, hu_max=600.0,
                 exclude_clean=True, augmenter=None, verbose=True):
        super().__init__(target_size, augment, augmenter)
        image_dir, mask_dir = Path(image_dir), Path(mask_dir)

        for p, what in [(image_dir, "image_dir"), (mask_dir, "mask_dir"),
                        (Path(meta_csv), "meta_csv")]:
            if not p.exists():
                raise FileNotFoundError(f"[LIDC] Nedostaje {what}: {p}")

        meta = pd.read_csv(meta_csv)
        if exclude_clean and "is_clean" in meta.columns:
            meta = meta[meta["is_clean"] == False].reset_index(drop=True)

        # Mapa patient_id -> folder, izgradjena jednom.
        # Stari kod je za SVAKI red radio os.listdir() cijelog image_dir-a i
        # substring pretragu — kvadratna slozenost, minute cekanja kod 1000+
        # redova, uz rizik da "0001" pogodi i folder "LIDC-IDRI-1000".
        folder_map = {}
        for d in sorted(os.listdir(image_dir)):
            if (image_dir / d).is_dir():
                digits = "".join(ch for ch in d if ch.isdigit())
                if digits:
                    folder_map.setdefault(digits.zfill(4), d)

        images, masks, labels, ids, groups = [], [], [], [], []
        missing = 0

        for _, row in meta.iterrows():
            pid = str(row["patient_id"]).zfill(4)
            folder = folder_map.get(pid)
            if folder is None:
                missing += 1
                continue

            img_p = image_dir / folder / f"{row['original_image']}.npy"
            msk_p = mask_dir / folder / f"{row['mask_image']}.npy"
            if not (img_p.exists() and msk_p.exists()):
                missing += 1
                continue

            img = window_hu(np.load(img_p), hu_min, hu_max)
            msk = (np.load(msk_p) > 0).astype(np.float32)
            if img.shape != msk.shape:
                missing += 1
                continue

            images.append(img)
            masks.append(msk)
            labels.append(1 if bool(row.get("is_cancer", False)) else 0)
            ids.append(f"{folder}/{row['original_image']}")
            groups.append(str(row["patient_id"]))

        if not images:
            raise RuntimeError(f"[LIDC] Nijedan validan uzorak u {image_dir}")

        # LIDC slice-ovi znaju imati razlicite dimenzije po pacijentu;
        # _finalize() ih sve svede na target_size prije stackanja.
        self._finalize(images, masks, labels, ids)
        self.groups = np.asarray(groups) if groups else None

        if verbose:
            print(f"[LIDC] Ucitano {len(self)} uzoraka iz {image_dir}")
            if missing:
                print(f"       preskoceno (nema fajla / nema foldera): {missing}")


# ============================================================================
# KOMBINOVANI DATASET (CBIS + LIDC)
# ============================================================================

class MixedDataset(SegClsDataset):
    """
    CBIS-DDSM i LIDC-IDRI u jednom datasetu, za trening jednog modela na oba.

    Arhitektura se NE mijenja — oba dataseta vec daju (1,S,S) u [0,1], pa isti
    UNet radi na oba. Ovdje se rjesavaju tri stvari koje inace tiho pokvare mix:

    1. NEBALANS IZMEDJU DOMENA
       LIDC ima 6938 uzoraka, CBIS 3101. Bez balansiranja LIDC dominira 2:1 i
       model se optimizuje uglavnom za CT. `domain_weights()` daje tezine koje
       izjednacavaju oba domena I obje klase unutar svakog.

    2. SUDAR IDENTIFIKATORA PACIJENATA
       CBIS koristi "P_00001", LIDC "1". Bez prefiksa split po pacijentu bi
       smatrao da su dva razlicita pacijenta isti (ili obrnuto), pa bi curenje
       proslo nezapazeno. Zato svaka grupa dobija prefiks domena.

    3. RAZLIKA U DOMENU — izmjereno, da se zna sta se ulazi
       udio nula:        CBIS 71.9%  |  LIDC 0.0%
       medijan lezije:   CBIS 0.24%  |  LIDC 1.33%
       kontrast lez-poz: CBIS +0.53  |  LIDC +0.28
       preklapanje histograma: 0.351 (1.0 = identicni)

       Nule kod CBIS-a dolaze iz maskiranja pozadine poslije segmentacije
       dojke — to je namjerno i CBIS-u pomaze. Ne uklanjamo ih zbog mixa, jer
       bi to pokvarilo CBIS, a CBIS je prioritet. Posljedica je da BatchNorm
       vidi dvije razlicite raspodjele; ako se to pokaze kao problem,
       rjesenje je GroupNorm (ne zavisi od batcha ni od domena), ne mijenjanje
       preprocessinga.

    PAZNJA NA MEMORIJU: 10039 uzoraka na 256x256 zauzima ~5.3 GB RAM-a,
    a na 512x512 preko 21 GB. Za mix koristiti 256.
    """

    name = "CBIS+LIDC"

    def __init__(self, cbis_root, lidc_image, lidc_mask, lidc_meta,
                 target_size=256, augment=False, augmenter=None,
                 hu_min=-1200.0, hu_max=600.0, abnormality="all", verbose=True):
        super().__init__(target_size, augment, augmenter)

        cbis = CBISDataset(root=cbis_root, target_size=target_size,
                           augment=False, abnormality=abnormality, verbose=verbose)
        lidc = LIDCDataset(image_dir=lidc_image, mask_dir=lidc_mask,
                           meta_csv=lidc_meta, target_size=target_size,
                           augment=False, hu_min=hu_min, hu_max=hu_max,
                           verbose=verbose)

        self.images = np.concatenate([cbis.images, lidc.images], axis=0)
        self.masks = np.concatenate([cbis.masks, lidc.masks], axis=0)
        self.labels = np.concatenate([cbis.labels, lidc.labels], axis=0)
        self.ids = [f"cbis/{i}" for i in cbis.ids] + [f"lidc/{i}" for i in lidc.ids]

        # domain: 0 = CBIS, 1 = LIDC — treba za balansirano uzorkovanje
        self.domain = np.concatenate([np.zeros(len(cbis), dtype=np.int64),
                                      np.ones(len(lidc), dtype=np.int64)])

        # Prefiks sprjecava sudar identifikatora izmedju dva dataseta
        cg = cbis.groups if cbis.groups is not None else np.array(cbis.ids)
        lg = lidc.groups if lidc.groups is not None else np.array(lidc.ids)
        self.groups = np.array([f"cbis:{g}" for g in cg] + [f"lidc:{g}" for g in lg])

        assert len(set(f"cbis:{g}" for g in cg) & set(f"lidc:{g}" for g in lg)) == 0, \
            "prefiks nije sprijecio sudar grupa"

        if verbose:
            print(f"\n[MIX] CBIS {len(cbis)} + LIDC {len(lidc)} = {len(self)} uzoraka")
            print(f"[MIX] pacijenata: CBIS {len(set(cg))} + LIDC {len(set(lg))} "
                  f"= {len(set(self.groups))}")
            ram = (self.images.nbytes + self.masks.nbytes) / 1e9
            print(f"[MIX] RAM: {ram:.2f} GB")
            for d, nm in [(0, "CBIS"), (1, "LIDC")]:
                sel = self.domain == d
                print(f"[MIX]   {nm}: {sel.sum()} uzoraka, "
                      f"maligno {100 * (self.labels[sel] == 1).mean():.1f}%, "
                      f"pokrivenost lezije {100 * self.masks[sel].mean():.3f}%")

    def domain_weights(self):
        """
        Tezine po uzorku koje izjednacavaju i domene i klase.

        Bez ovoga LIDC (6938) nadglasa CBIS (3101) u omjeru 2.2:1, pa model
        vidi dvostruko vise CT-a nego mamografije i optimizuje se za pogresan
        zadatak kad je CBIS prioritet.
        """
        w = np.zeros(len(self), dtype=np.float64)
        for d in np.unique(self.domain):
            dsel = self.domain == d
            n_d = dsel.sum()
            for c in (0, 1):
                sel = dsel & (self.labels == c)
                n_c = sel.sum()
                if n_c:
                    # 1/(broj domena * broj klasa * velicina celije)
                    w[sel] = 1.0 / (len(np.unique(self.domain)) * 2 * n_c)
        w = w / w.sum() * len(self)
        return torch.tensor(w, dtype=torch.float32)

    def summary(self):
        super().summary()
        for d, nm in [(0, "CBIS"), (1, "LIDC")]:
            sel = self.domain == d
            if sel.sum():
                print(f"  {nm:<6}: {sel.sum():>5} uzoraka  "
                      f"maligno {int((self.labels[sel] == 1).sum()):>4}  "
                      f"benigno {int((self.labels[sel] == 0).sum()):>4}")
        print()


# ============================================================================
# STRATIFIKOVANI SPLIT
# ============================================================================

def stratified_split(labels, val_frac=0.15, test_frac=0.15, seed=42, groups=None):
    """
    Podjela na train/val/test uz ocuvanje omjera klasa u svakom dijelu.

    groups : niz identifikatora (npr. patient_id), iste duzine kao labels.
        Ako je dat, SVE slike jednog pacijenta idu u isti dio.

    ZASTO JE groups OBAVEZAN U PRAKSI
    ---------------------------------
    Kod CBIS-DDSM jedan pacijent ima vise projekcija iste dojke (LEFT_CC,
    LEFT_MLO...) — to su snimci ISTE lezije iz drugog ugla. Kod LIDC-a jedan
    nodul daje vise susjednih slice-ova. Ako se dijeli po uzorku, model u
    testu vidi leziju koju je vec ucio, samo iz drugog ugla.

    Izmjereno na ovom datasetu prije ispravke: 69.2% test uzoraka pripadalo
    je pacijentu koji je i u treningu (prosjecno 1.98 slike po pacijentu).
    Test metrike su zbog toga bile optimisticne — mjerile su djelimicno
    pamcenje, a ne generalizaciju na nove pacijente.

    Vraca (train_idx, val_idx, test_idx) kao np.ndarray. Deterministicno za
    dati seed.
    """
    labels = np.asarray(labels)

    if groups is not None:
        return _grouped_split(labels, np.asarray(groups),
                              val_frac, test_frac, seed)

    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []

    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))
        # Sa vrlo malo uzoraka u klasi, garantuj bar po jedan u val i test
        if n >= 3:
            n_test = max(n_test, 1)
            n_val = max(n_val, 1)
        n_test = min(n_test, max(n - 2, 0))
        n_val = min(n_val, max(n - n_test - 1, 0))

        test_idx.extend(idx[:n_test])
        val_idx.extend(idx[n_test:n_test + n_val])
        train_idx.extend(idx[n_test + n_val:])

    train_idx = np.array(sorted(train_idx), dtype=np.int64)
    val_idx = np.array(sorted(val_idx), dtype=np.int64)
    test_idx = np.array(sorted(test_idx), dtype=np.int64)

    assert len(set(train_idx) & set(val_idx)) == 0, "train i val se preklapaju"
    assert len(set(train_idx) & set(test_idx)) == 0, "train i test se preklapaju"
    assert len(set(val_idx) & set(test_idx)) == 0, "val i test se preklapaju"
    return train_idx, val_idx, test_idx


def _grouped_split(labels, groups, val_frac, test_frac, seed):
    """
    Split po grupama (pacijentima) uz priblizno ocuvanje omjera klasa.

    Grupe se stratifikuju po svojoj "grupnoj labeli" — maligno ako je bilo
    koja slika tog pacijenta maligna. Zatim se u svakoj klasi grupe redaju
    nasumicno i pune se test, pa val, dok se ne dostigne ciljani udio SLIKA
    (ne grupa), jer se grupe razlikuju po velicini.
    """
    rng = np.random.default_rng(seed)

    members = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)

    group_label = {g: int(labels[idx].max()) for g, idx in members.items()}

    train_idx, val_idx, test_idx = [], [], []

    for cls in sorted(set(group_label.values())):
        gs = [g for g, l in group_label.items() if l == cls]
        rng.shuffle(gs)

        n_imgs = sum(len(members[g]) for g in gs)
        want_test = n_imgs * test_frac
        want_val = n_imgs * val_frac

        got_test = got_val = 0
        for g in gs:
            k = len(members[g])
            # Popuni test dok ne dodje do cilja, pa val, ostatak u train.
            # Poredimo sa polovinom grupe da ne prebacimo cilj sistematski.
            if got_test + k / 2 <= want_test:
                test_idx.extend(members[g]); got_test += k
            elif got_val + k / 2 <= want_val:
                val_idx.extend(members[g]); got_val += k
            else:
                train_idx.extend(members[g])

    train_idx = np.array(sorted(train_idx), dtype=np.int64)
    val_idx = np.array(sorted(val_idx), dtype=np.int64)
    test_idx = np.array(sorted(test_idx), dtype=np.int64)

    # Ista grupa ne smije zavrsiti u dva dijela — to je cijela poenta
    for a, b, nm in [(train_idx, test_idx, "train/test"),
                     (train_idx, val_idx, "train/val"),
                     (val_idx, test_idx, "val/test")]:
        overlap = {groups[i] for i in a} & {groups[i] for i in b}
        assert not overlap, f"grupa curi izmedju {nm}: {sorted(overlap)[:5]}"

    return train_idx, val_idx, test_idx


def build_dataset(cfg, paths_cbis=None, paths_lidc=None, verbose=True):
    """
    Kreira dataset prema cfg.dataset ("cbis" ili "lidc").
    Vraca dataset BEZ augmentacije — nju ukljucuje make_splits za train dio.
    """
    ds_name = cfg.dataset.lower()

    if ds_name == "cbis":
        from config import DEFAULT_CBIS
        p = paths_cbis or DEFAULT_CBIS
        ds = CBISDataset(root=p.root, target_size=cfg.target_size,
                         augment=False, verbose=verbose,
                         abnormality=getattr(cfg, "abnormality", "all"))
        if ds.abnormality != "all":
            ds.name = f"CBIS-DDSM ({ds.abnormality})"
        return ds

    if ds_name == "lidc":
        from config import DEFAULT_LIDC
        p = paths_lidc or DEFAULT_LIDC
        return LIDCDataset(image_dir=p.image_dir, mask_dir=p.mask_dir,
                           meta_csv=p.meta_csv, target_size=cfg.target_size,
                           augment=False, hu_min=p.hu_min, hu_max=p.hu_max,
                           verbose=verbose)

    if ds_name == "mixed":
        from config import DEFAULT_CBIS, DEFAULT_LIDC
        pc = paths_cbis or DEFAULT_CBIS
        pl = paths_lidc or DEFAULT_LIDC
        return MixedDataset(
            cbis_root=pc.root, lidc_image=pl.image_dir, lidc_mask=pl.mask_dir,
            lidc_meta=pl.meta_csv, target_size=cfg.target_size, augment=False,
            hu_min=pl.hu_min, hu_max=pl.hu_max,
            abnormality=getattr(cfg, "abnormality", "all"), verbose=verbose)

    raise ValueError(f"Nepoznat dataset '{cfg.dataset}' — podrzano: cbis, lidc, mixed")


def make_splits(dataset, cfg, verbose=True):
    """
    Stratifikovani split + dva pogleda na iste podatke:
    train sa augmentacijom, val/test bez nje.

    Vraca (train_subset, val_subset, test_subset, indices_dict)
    """
    from torch.utils.data import Subset

    groups = getattr(dataset, "groups", None)
    tr, va, te = stratified_split(dataset.labels, cfg.val_split,
                                  cfg.test_split, cfg.seed, groups=groups)

    aug_view = dataset.clone_view(augment=True)     # dijeli RAM sa `dataset`
    eval_view = dataset.clone_view(augment=False)

    if verbose:
        lab = dataset.labels
        print(f"\n[SPLIT] stratifikovan, seed={cfg.seed}")
        for nm, ix in [("train", tr), ("val", va), ("test", te)]:
            n_mal = int((lab[ix] == 1).sum())
            pct = 100.0 * n_mal / max(len(ix), 1)
            print(f"  {nm:<6}: {len(ix):>5} uzoraka  |  maligno {n_mal:>4} ({pct:5.1f}%)")
        if groups is not None:
            n_g = len(set(groups))
            print(f"  split po pacijentu: {n_g} pacijenata, "
                  f"{len(dataset)/n_g:.2f} slika/pacijentu")
            print(f"  curenje pacijenta izmedju train i test: "
                  f"{len(set(groups[tr]) & set(groups[te]))}")
        else:
            print("  [!] nema patient_id — split ide po uzorku, moguce curenje")
        print(f"  augmentacija: train=DA  val=NE  test=NE")

    return (
        Subset(aug_view, tr),
        Subset(eval_view, va),
        Subset(eval_view, te),
        {"train": tr.tolist(), "val": va.tolist(), "test": te.tolist(),
         "seed": cfg.seed},
    )


# ============================================================================
# SELF-TEST  ->  python datasets.py
# ============================================================================

if __name__ == "__main__":
    print("=== Test datasets.py ===\n")

    # --- Stratifikacija ---------------------------------------------------
    print("Stratifikovani split (300 benigno, 100 maligno):")
    labels = np.array([0] * 300 + [1] * 100)
    tr, va, te = stratified_split(labels, 0.15, 0.15, seed=42)
    for nm, ix in [("train", tr), ("val", va), ("test", te)]:
        pct = 100.0 * (labels[ix] == 1).mean()
        print(f"  {nm:<6}: n={len(ix):>3}  maligno={pct:5.1f}%")
        assert 20.0 < pct < 30.0, "omjer klasa mora ostati ~25% u svakom dijelu"
    assert len(tr) + len(va) + len(te) == 400, "nijedan uzorak se ne smije izgubiti"
    print("  OK — omjer klasa ocuvan, nista izgubljeno\n")

    # Determinizam
    tr2, _, _ = stratified_split(labels, 0.15, 0.15, seed=42)
    assert np.array_equal(tr, tr2), "isti seed mora dati isti split"
    tr3, _, _ = stratified_split(labels, 0.15, 0.15, seed=7)
    assert not np.array_equal(tr, tr3), "razliciti seed mora dati drugi split"
    print("Determinizam: isti seed -> isti split, drugi seed -> drugi split  OK\n")

    # Ekstremni nebalans
    tiny = np.array([0] * 50 + [1] * 3)
    tr_t, va_t, te_t = stratified_split(tiny, 0.15, 0.15, seed=1)
    assert (tiny[va_t] == 1).sum() >= 1 and (tiny[te_t] == 1).sum() >= 1, \
        "sa 3 pozitivna, val i test moraju dobiti bar po jedan"
    print(f"Ekstremni nebalans (3 maligna): train={len(tr_t)} val={len(va_t)} "
          f"test={len(te_t)}, maligno u val/test = "
          f"{(tiny[va_t] == 1).sum()}/{(tiny[te_t] == 1).sum()}  OK\n")

    # --- Sinteticki dataset -----------------------------------------------
    class FakeDataset(SegClsDataset):
        name = "SYNTHETIC"

        def __init__(self, n=40, size=64, **kw):
            super().__init__(target_size=size, **kw)
            rng = np.random.default_rng(0)
            imgs, msks, lbls = [], [], []
            for i in range(n):
                img = rng.random((size, size)).astype(np.float32) * 0.3
                msk = np.zeros((size, size), np.float32)
                cy, cx = rng.integers(20, size - 20, 2)
                cv2.circle(msk, (int(cx), int(cy)), 6, 1.0, -1)
                img[msk > 0] += 0.5
                imgs.append(np.clip(img, 0, 1))
                msks.append(msk)
                lbls.append(int(i % 3 == 0))
            self._finalize(imgs, msks, lbls)

    ds = FakeDataset(n=40, size=64)
    ds.summary()

    img, mask, lbl = ds[0]
    assert img.shape == (1, 64, 64) and mask.shape == (1, 64, 64)
    assert img.dtype == torch.float32 and lbl.dtype == torch.float32
    assert 0.0 <= img.min() and img.max() <= 1.0
    assert set(torch.unique(mask).tolist()).issubset({0.0, 1.0})
    print(f"Format: img{tuple(img.shape)} mask{tuple(mask.shape)} label={lbl.item()}  OK")

    # --- Augmentacija mijenja sliku ali cuva poravnanje --------------------
    ds_aug = ds.clone_view(augment=True)
    a1, m1, _ = ds_aug[0]
    a2, m2, _ = ds_aug[0]
    assert not torch.allclose(a1, a2), "augmentacija mora davati razlicite uzorke"
    assert m1.sum() > 0 and m2.sum() > 0, "augmentacija ne smije unistiti masku"
    assert set(torch.unique(m1).tolist()).issubset({0.0, 1.0})
    print(f"Augmentacija: dva poziva daju razlicite slike, maska ostaje binarna "
          f"({int(m1.sum())} / {int(m2.sum())} px)  OK")

    # Bez augmentacije mora biti determinisano
    b1, _, _ = ds[0]
    b2, _, _ = ds[0]
    assert torch.allclose(b1, b2), "bez augmentacije mora biti isto"
    print("Bez augmentacije: determinisano  OK")

    # Dijeljenje RAM-a
    assert ds_aug.images is ds.images, "clone_view mora dijeliti nizove, ne kopirati"
    print("clone_view dijeli RAM (bez dupliranja memorije)  OK")

    # --- make_splits ------------------------------------------------------
    from config import TrainConfig
    cfg = TrainConfig(target_size=64, val_split=0.2, test_split=0.2, seed=42)
    train_s, val_s, test_s, idxs = make_splits(ds, cfg)
    assert len(train_s) + len(val_s) + len(test_s) == len(ds)
    assert train_s.dataset.augment is True, "train mora imati augmentaciju"
    assert val_s.dataset.augment is False, "val NE smije imati augmentaciju"
    assert test_s.dataset.augment is False, "test NE smije imati augmentaciju"
    print("\nmake_splits: train augmentiran, val/test cisti  OK")

    # --- DataLoader -------------------------------------------------------
    from torch.utils.data import DataLoader
    dl = DataLoader(train_s, batch_size=4, shuffle=True, num_workers=0)
    bi, bm, bl = next(iter(dl))
    assert bi.shape == (4, 1, 64, 64) and bl.shape == (4,)
    print(f"DataLoader batch: img{tuple(bi.shape)} mask{tuple(bm.shape)} "
          f"label{tuple(bl.shape)}  OK")

    # --- pos_weight / sample_weights --------------------------------------
    n_ben, n_mal = ds.class_counts()
    assert abs(ds.pos_weight() - n_ben / n_mal) < 1e-6
    assert len(ds.sample_weights()) == len(ds)
    print(f"pos_weight={ds.pos_weight():.3f} (benigno={n_ben}, maligno={n_mal})  OK")

    print("\n=== SVI TESTOVI DATASETA PROSLI ===")
