"""
stage2.py
=========
DRUGA FAZA: isti ResNet34-UNet (segmentacija + klasifikacija), ali na uvecanom
isjecku oko lezije u NATIVNOJ rezoluciji skenera.

    Faza 1 (patch_mass_cosema): cijeli snimak 2048 px, klizni prozor -> gdje je lezija
    Faza 2 (ovaj fajl):          isjecak oko nalaza iz originalne slike (~5000 px)
                                 -> precizna granica + benigno/maligno

    python stage2.py train --native D:/Ajna/CBIS_Native_mass --hires D:/Ajna/CBIS_HiRes_mass \\
        --stage1-maps runs/stage1_maps --init runs/patch_mass_cosema/best_model.pth \\
        --out-dir runs --run-name stage2_mass

ISJECAK
-------
Stranica S (nativni px) = clip(context * max(visina, sirina lezije), min_side, -),
pa se svodi na 512x512. Mala lezija (medijan ~300 px nativno) se tako gleda
~1:1 — 2.6x vise detalja nego u fazi 1; velika dobije dovoljno okoline.

TRENING (sta druga faza mora nauciti)
-------------------------------------
- pozitivni isjecci: oko prave lezije, ali POMJERENI i SKALIRANI nasumicno,
  jer ce na testu centar i velicinu davati faza 1, koja nije savrsena;
- negativni isjecci (p_neg): prvenstveno LAZNI NALAZI faze 1 na toj slici
  (tvrdi negativi), inace nasumicno tkivo — faza 2 mora umjeti reci "nije lezija".
Klasifikacijska oznaka je oznaka slike na svakom isjecku, isto kao u fazi 1.

Nula novih parametara u odnosu na fazu 1: ista arhitektura, tezine faze 1
kao pocetak (--init), jer vec poznaju mamografiju.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from datasets import Augmenter

CROP = 512


# ============================================================================
# GEOMETRIJA ISJECKA
# ============================================================================

def components(binary, min_px=10):
    """Komponente binarne maske: lista (y0, y1, x0, x1, area) sortirana po povrsini."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    out = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a >= min_px:
            out.append((int(y), int(y + h), int(x), int(x + w), int(a), k))
    return sorted(out, key=lambda c: -c[4]), lab


def crop_box(cy, cx, side_nat, H, W):
    """Kvadrat stranice side_nat centriran na (cy, cx) u nativnim koordinatama."""
    s = int(round(side_nat))
    y0, x0 = int(round(cy - s / 2)), int(round(cx - s / 2))
    return y0, y0 + s, x0, x0 + s


def read_crop(arr, box, out=CROP, is_mask=False):
    """Isjecak iz (mmap) niza, van slike = 0, sveden na out x out."""
    y0, y1, x0, x1 = box
    H, W = arr.shape
    s = y1 - y0
    buf = np.zeros((s, s), dtype=np.float32)
    sy0, sx0, sy1, sx1 = max(0, y0), max(0, x0), min(H, y1), min(W, x1)
    if sy1 > sy0 and sx1 > sx0:
        buf[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = arr[sy0:sy1, sx0:sx1]
    if is_mask:
        buf = (buf > 0).astype(np.float32)
    interp = cv2.INTER_AREA if s > out else cv2.INTER_LINEAR
    r = cv2.resize(buf, (out, out), interpolation=interp)
    return (r > 0.5).astype(np.float32) if is_mask else r


def side_for(bbox_h, bbox_w, context, min_side):
    return max(min_side, context * max(bbox_h, bbox_w))


TOPHAT_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))   # ~0.75 mm nativno


def _native_crop(arr, box):
    y0, y1, x0, x1 = box
    H, W = arr.shape
    s = y1 - y0
    buf = np.zeros((s, s), dtype=np.float32)
    sy0, sx0, sy1, sx1 = max(0, y0), max(0, x0), min(H, y1), min(W, x1)
    if sy1 > sy0 and sx1 > sx0:
        buf[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = arr[sy0:sy1, sx0:sx1]
    return buf


def make_input(nat, box, out=CROP, channels=1, nat_raw=None):
    """
    Ulaz druge faze za jedan isjecak, [0,1] float32.
      channels=1 : (out, out)      — CLAHE slika (kao do sad)
      channels=3 : (out, out, 3)   — [bez CLAHE, CLAHE, bijeli top-hat CLAHE-a]
    Top-hat se racuna u NATIVNOJ rezoluciji, prije smanjivanja, jer su
    mikrokalcifikacije velike par piksela i smanjivanje bi ih izbrisalo.
    """
    if channels == 1:
        return read_crop(nat, box, out=out).astype(np.float32) / 255.0
    c1 = _native_crop(nat, box)
    c0 = _native_crop(nat_raw, box)
    c2 = np.clip(cv2.morphologyEx(c1, cv2.MORPH_TOPHAT, TOPHAT_K) * 4.0, 0, 255)
    s = c1.shape[0]
    interp = cv2.INTER_AREA if s > out else cv2.INTER_LINEAR
    x = np.stack([cv2.resize(c, (out, out), interpolation=interp) for c in (c0, c1, c2)], -1)
    return x.astype(np.float32) / 255.0


# ============================================================================
# DATASET
# ============================================================================

class CropDataset(Dataset):
    """
    recs  : zapisi iz PatchDataset (HiRes) — {'file', 'label', 'h', 'w', ...}
    mode  : 'train' (nasumicno + augmentacija) | 'val' (deterministicno:
            po slici jedan pozitivni i jedan negativni isjecak)
    """

    def __init__(self, recs, native_root, hires_root, stage1_dir, mode="train",
                 context=2.0, min_side=512, p_neg=0.3, s1_thr=0.5, seed=None,
                 crop=CROP, neg_cls="image", channels=1, native_raw_root=None):
        self.recs = list(recs)
        self.native = Path(native_root); self.hires = Path(hires_root)
        self.s1 = Path(stage1_dir) if stage1_dir else None
        self.mode = mode; self.context = context; self.min_side = min_side
        self.p_neg = p_neg; self.s1_thr = s1_thr
        self.crop = int(crop)
        self.channels = int(channels)
        self.native_raw = Path(native_raw_root) if native_raw_root else None
        assert self.channels == 1 or self.native_raw is not None, "3 kanala traze --native-raw"
        # "ignore": isjecak bez lezije ne uci klasifikaciju (oznaka -1)
        self.neg_cls = neg_cls
        self.rng = np.random.default_rng(seed)
        self.augmenter = Augmenter(rotate_deg=15.0, scale=0.0, shift=0.0, seed=seed)
        self.labels = np.array([r["label"] for r in self.recs], dtype=np.int64)
        self._geo = {}

    # --- geometrija po slici, kesirano (sve iz HiRes, pa x skala -> nativno) --
    def _geometry(self, i):
        if i in self._geo:
            return self._geo[i]
        rec = self.recs[i]; f = rec["file"]
        hm = np.load(self.hires / "masks" / f)
        nat = np.load(self.native / "images" / f, mmap_mode="r")
        sy, sx = nat.shape[0] / hm.shape[0], nat.shape[1] / hm.shape[1]
        les, _ = components(hm > 0)
        fps = []
        if self.s1 is not None and (self.s1 / f).exists():
            pm = np.load(self.s1 / f)
            comps, lab = components(pm > int(255 * self.s1_thr))
            for c in comps:
                inside = (hm[lab == c[5]] > 0).mean()
                if inside < 0.1:                 # nalaz faze 1 koji NIJE lezija
                    fps.append(c)
        g = {"sy": sy, "sx": sx, "les": les, "fps": fps, "nat_shape": nat.shape}
        self._geo[i] = g
        return g

    def _box_for(self, comp, g, jitter, rng):
        y0, y1, x0, x1 = comp[:4]
        cy, cx = (y0 + y1) / 2 * g["sy"], (x0 + x1) / 2 * g["sx"]
        bh, bw = (y1 - y0) * g["sy"], (x1 - x0) * g["sx"]
        side = side_for(bh, bw, self.context, self.min_side)
        if jitter:
            side *= rng.uniform(0.75, 1.4)
            cy += rng.uniform(-0.25, 0.25) * side
            cx += rng.uniform(-0.25, 0.25) * side
        return crop_box(cy, cx, side, *g["nat_shape"])

    def _random_tissue_box(self, g, rng, img):
        H, W = g["nat_shape"]
        side = self.min_side * rng.uniform(1.0, 2.5)
        for _ in range(30):
            cy, cx = rng.uniform(side / 2, H - side / 2), rng.uniform(side / 2, W - side / 2)
            if img[int(cy), int(cx)] > 0:
                break
        return crop_box(cy, cx, side, H, W)

    def __len__(self):
        return len(self.recs) * (2 if self.mode == "val" else 1)

    def __getitem__(self, idx):
        n = len(self.recs); i = idx % n
        rec = self.recs[i]; g = self._geometry(i)
        img = np.load(self.native / "images" / rec["file"], mmap_mode="r")
        msk = np.load(self.native / "masks" / rec["file"], mmap_mode="r")

        if self.mode == "val":
            rng = np.random.default_rng(1000 + i)
            positive = idx < n
            if positive:                                  # pozitivni, bez pomaka
                box = self._box_for(g["les"][0], g, False, rng)
            elif g["fps"]:                                # najveci lazni nalaz faze 1
                box = self._box_for(g["fps"][0], g, False, rng)
            else:
                box = self._random_tissue_box(g, rng, img)
        else:
            rng = self.rng
            positive = rng.random() >= self.p_neg
            if positive:
                comp = g["les"][rng.integers(0, len(g["les"]))]
                box = self._box_for(comp, g, True, rng)
            elif g["fps"] and rng.random() < 0.7:
                box = self._box_for(g["fps"][rng.integers(0, len(g["fps"]))], g, True, rng)
            else:
                box = self._random_tissue_box(g, rng, img)

        raw = (np.load(self.native_raw / "images" / rec["file"], mmap_mode="r")
               if self.channels == 3 else None)
        ip = make_input(img, box, self.crop, self.channels, raw)
        mp = read_crop(msk, box, out=self.crop, is_mask=True)
        if self.mode == "train":
            ip, mp = self.augmenter(ip, mp)
            mp = (mp > 0.5).astype(np.float32)
        ip = np.ascontiguousarray(ip.transpose(2, 0, 1) if ip.ndim == 3 else ip[None])
        return (torch.from_numpy(ip),
                torch.from_numpy(np.ascontiguousarray(mp)[None]),
                torch.tensor(float(rec["label"]) if positive or self.neg_cls == "image" else -1.0))

    def sample_weights(self):
        b, m = int((self.labels == 0).sum()), int((self.labels == 1).sum())
        n = len(self.labels)
        return torch.tensor(np.where(self.labels == 1, n / (2.0 * m), n / (2.0 * b)),
                            dtype=torch.float32)


# ============================================================================
# TRENING
# ============================================================================

def train_main(a):
    from config import TrainConfig, get_device, select_amp_dtype
    from losses import SegClsLoss
    from metrics import format_metrics
    from patch_dataset import PatchDataset
    from train import evaluate_epoch, plot_history, train_one_epoch
    from unet import build_model

    device = get_device()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    run_dir = Path(a.out_dir) / a.run_name; run_dir.mkdir(parents=True, exist_ok=True)

    init = torch.load(a.init, map_location="cpu", weights_only=False)
    sp = init["split"]
    full = PatchDataset(a.hires, patch=512, mode="val", abnormality="all", verbose=False)  # folder je jedne vrste
    assert len(sp["train"]) + len(sp["val"]) + len(sp["test"]) == len(full.recs)
    nat_meta = pd.read_csv(Path(a.native) / "metadata.csv")
    have = set(nat_meta["file"])
    assert all(r["file"] in have for r in full.recs), "nativni dataset nije kompletan"
    R = lambda ix: [full.recs[int(i)] for i in ix]
    tr, va = R(sp["train"]), R(sp["val"])
    leak = {r["patient"] for r in tr} & {full.recs[int(i)]["patient"] for i in sp["test"]}
    assert not leak
    print(f"[SPLIT] iz {a.init}: train {len(tr)} val {len(va)} test {len(sp['test'])}, curenje 0")

    ds_tr = CropDataset(tr, a.native, a.hires, a.stage1_maps, "train", a.context,
                        a.min_side, a.p_neg, seed=a.seed, crop=a.crop, neg_cls=a.neg_cls,
                        channels=a.channels, native_raw_root=a.native_raw)
    ds_va = CropDataset(va, a.native, a.hires, a.stage1_maps, "val", a.context, a.min_side,
                        crop=a.crop, neg_cls=a.neg_cls, channels=a.channels,
                        native_raw_root=a.native_raw)
    print(f"[ULAZ] kanala: {a.channels}" + (" (bez CLAHE, CLAHE, top-hat)" if a.channels == 3 else ""))
    print(f"[CROP] ulaz {a.crop}x{a.crop}, klasifikacija na negativima: {a.neg_cls}")
    n_fp = sum(1 for i in range(len(tr)) if ds_tr._geometry(i)["fps"])
    print(f"[NEG] {n_fp}/{len(tr)} train slika ima lazni nalaz faze 1 (tvrdi negativi)")

    pin = device.type == "cuda"
    dl_tr = DataLoader(ds_tr, batch_size=a.batch_size, drop_last=True, num_workers=0,
                       pin_memory=pin, sampler=WeightedRandomSampler(
                           ds_tr.sample_weights(), len(ds_tr), replacement=True))
    dl_va = DataLoader(ds_va, batch_size=a.batch_size, shuffle=False, num_workers=0,
                       pin_memory=pin)

    cfg = TrainConfig(dataset="cbis", abnormality=a.abnormality, target_size=a.crop,
                      cls_pool="mask", encoder="resnet34", pretrained=False,
                      batch_size=a.batch_size, epochs=a.epochs, lr=a.lr, seed=a.seed,
                      monitor="val_composite", out_dir=a.out_dir, run_name=a.run_name)
    model = build_model(cfg, in_channels=a.channels).to(device)
    sd = dict(init["model_state_dict"])
    w = sd["stem.0.weight"]
    if w.shape[1] != a.channels:
        # 1-kanalni prvi sloj faze 1 -> 3 kanala: ista tezina podijeljena na kanale,
        # pa model na pocetku vidi isto sto i prije (prosjek kanala ~ stari ulaz)
        sd["stem.0.weight"] = w.repeat(1, a.channels, 1, 1) / a.channels
    model.load_state_dict(sd)
    print(f"[INIT] tezine faze 1 ({a.init}, epoha {init['epoch']})")

    b, m = int((ds_tr.labels == 0).sum()), int((ds_tr.labels == 1).sum())
    criterion = SegClsLoss(seg_weight=cfg.seg_weight, cls_weight=cfg.cls_weight,
                           dice_weight=cfg.dice_weight, focal_alpha=cfg.focal_alpha,
                           focal_gamma=cfg.focal_gamma, pos_weight=b / m).to(device)
    optimizer = torch.optim.AdamW([
        {"params": list(model.encoder_parameters()), "lr": a.lr * 0.1},
        {"params": list(model.decoder_parameters()), "lr": a.lr},
    ], weight_decay=cfg.weight_decay)
    amp_dtype, need_scaler = select_amp_dtype(device, "auto")
    scaler = torch.amp.GradScaler("cuda", enabled=need_scaler)

    history, best, start = [], -1.0, 1
    last = run_dir / "last.pth"
    if a.resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"]); optimizer.load_state_dict(ck["optimizer_state_dict"])
        start, best = ck["epoch"] + 1, ck["best"]
        history = json.loads((run_dir / "history.json").read_text())
        history = [h for h in history if h["epoch"] < start]
        print(f"[RESUME] od epohe {start}, najbolji {best:.4f}")
    for g in optimizer.param_groups:
        g.setdefault("initial_lr", g["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=a.epochs, eta_min=1e-6, last_epoch=start - 2)
    no_imp = 0

    for epoch in range(start, a.epochs + 1):
        t0 = time.time()
        tr_loss, tr_seg, tr_cls = train_one_epoch(model, dl_tr, criterion, optimizer, scaler,
                                                  device, cfg, epoch, a.epochs, amp_dtype=amp_dtype)
        va_loss, va_seg, va_cls, _ = evaluate_epoch(model, dl_va, criterion, device, cfg,
                                                    amp_dtype=amp_dtype)
        scheduler.step()
        comp = 0.6 * va_seg["dice"] + 0.4 * va_cls["auc"]
        print(f"Epoha {epoch}/{a.epochs} ({time.time() - t0:.0f}s)\n"
              f"  train loss={tr_loss['total']:.4f} {format_metrics(tr_seg, tr_cls)}\n"
              f"  val   loss={va_loss['total']:.4f} {format_metrics(va_seg, va_cls)}", flush=True)
        history.append({"epoch": epoch, "lr": optimizer.param_groups[1]["lr"],
                        "train_loss": tr_loss["total"], "train_dice": tr_seg["dice"],
                        "train_auc": tr_cls["auc"], "val_loss": va_loss["total"],
                        "val_dice": va_seg["dice"], "val_precision": va_seg["precision"],
                        "val_recall": va_seg["recall"], "val_auc": va_cls["auc"],
                        "val_composite": comp, "time_s": round(time.time() - t0, 1)})
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        state = {"epoch": epoch, "model_state_dict": model.state_dict(),
                 "config": cfg.__dict__, "split": sp, "context": a.context,
                 "min_side": a.min_side, "stage": 2, "crop": a.crop, "neg_cls": a.neg_cls, "in_channels": a.channels, "monitor_value": comp,
                 "dataset_name": f"CBIS stage2 (native crops, {a.abnormality})"}
        if comp > best:
            best, no_imp = comp, 0
            torch.save(state, run_dir / "best_model.pth")
            print(f"  >> SACUVAN najbolji (val_composite={comp:.4f})")
        else:
            no_imp += 1
        torch.save({**state, "optimizer_state_dict": optimizer.state_dict(), "best": best}, last)
        if no_imp >= a.early_stop:
            print(f"[EARLY STOP] {a.early_stop} epoha bez napretka"); break
    plot_history(history, run_dir / "training_history.png", "stage2")
    print("STAGE2 TRENING GOTOV")


def main():
    p = argparse.ArgumentParser(description="Druga faza UNet-a na nativnim isjeccima")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--native", required=True)
    t.add_argument("--hires", required=True)
    t.add_argument("--stage1-maps", required=True)
    t.add_argument("--init", required=True, help="checkpoint faze 1 (tezine + split)")
    t.add_argument("--out-dir", required=True)
    t.add_argument("--run-name", default="stage2_mass")
    t.add_argument("--abnormality", choices=["mass", "calc"], default="mass")
    t.add_argument("--context", type=float, default=2.0)
    t.add_argument("--min-side", type=int, default=512)
    t.add_argument("--p-neg", type=float, default=0.3)
    t.add_argument("--crop", type=int, default=CROP,
                   help="ulaz mreze; 768 cuva ~punu rezoluciju i kod vecih isjecaka (kalcifikacije)")
    t.add_argument("--channels", type=int, choices=[1, 3], default=1)
    t.add_argument("--native-raw", default=None, help="CBIS_NativeRaw_* (kanal bez CLAHE-a)")
    t.add_argument("--neg-cls", choices=["image", "ignore"], default="image",
                   help="ignore: isjecak bez lezije ne uci benigno/maligno")
    t.add_argument("--epochs", type=int, default=24)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--early-stop", type=int, default=8)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.cmd == "train":
        train_main(a)


if __name__ == "__main__":
    main()
