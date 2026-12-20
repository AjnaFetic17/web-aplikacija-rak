"""
evaluate.py
===========
Evaluacija istreniranog modela — na istom datasetu ili na drugom
(cross-dataset provjera generalizacije).

    # Test split istog dataseta na kojem je treniran:
    python evaluate.py --model runs/cbis_.../best_model.pth

    # Cijeli dataset, ne samo test split:
    python evaluate.py --model runs/cbis_.../best_model.pth --split all

    # Model treniran na CBIS-u, pusten na LIDC (koliko generalizuje):
    python evaluate.py --model runs/cbis_.../best_model.pth --dataset lidc

Sve sto treba za reprodukciju (arhitektura, velicina ulaza, indeksi splita,
prag klasifikacije) cita se iz checkpointa. CLI argumenti sluze samo da se
nesto od toga namjerno promijeni.

Izlaz:
    metrics.json          sve metrike
    predictions.png       slika / stvarna maska / predikcija / overlay
    roc_curve.png         ROC + matrica konfuzije
    per_sample.csv        Dice i vjerovatnoca po uzorku (za trazenje outliera)
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from config import (CBISPaths, LIDCPaths, TrainConfig, get_device,
                    select_amp_dtype)
from datasets import build_dataset
from metrics import (ClassificationMeter, SegmentationMeter, roc_curve_points)
from unet import build_model


# ============================================================================
# UCITAVANJE MODELA
# ============================================================================

def load_checkpoint(model_path, device):
    ckpt = torch.load(model_path, map_location=device, weights_only=False)

    cfg_dict = ckpt.get("config", {})
    known = set(TrainConfig.__dataclass_fields__)
    cfg = TrainConfig(**{k: v for k, v in cfg_dict.items() if k in known})

    model = build_model(cfg, in_channels=ckpt.get("in_channels", 1)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"[MODEL] {model_path}")
    print(f"        treniran na : {ckpt.get('dataset_name', '?')}")
    print(f"        epoha       : {ckpt.get('epoch', '?')}")
    from preprocessing import as_hw as _as_hw
    _th, _tw = _as_hw(cfg.target_size)
    print(f"        ulaz        : {_th}x{_tw}, "
          f"base_filters={cfg.base_filters}, depth={cfg.depth}")
    print(f"        prag klas.  : {ckpt.get('cls_threshold', 0.5):.3f} (sa validacije)")
    return model, cfg, ckpt


# ============================================================================
# EVALUACIJA
# ============================================================================

@torch.no_grad()
def run_evaluation(model, loader, device, amp_dtype=None, seg_threshold=0.5):
    """Prolazi kroz loader i vraca (seg_meter, cls_meter, per_sample lista)."""
    seg_meter = SegmentationMeter(threshold=seg_threshold)
    cls_meter = ClassificationMeter()
    per_sample = []
    amp_on = amp_dtype is not None

    for images, masks, labels in tqdm(loader, desc="Evaluacija", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type,
                            dtype=amp_dtype or torch.float32,
                            enabled=amp_on):
            seg_logits, cls_logits = model(images)

        seg_logits = seg_logits.float()
        cls_logits = cls_logits.float()
        seg_meter.update(seg_logits, masks)
        cls_meter.update(cls_logits, labels)

        # Po uzorku — da se mogu naci najgori slucajevi
        pred = (torch.sigmoid(seg_logits) > seg_threshold).float()
        b = pred.shape[0]
        p = pred.reshape(b, -1)
        t = (masks > 0.5).float().reshape(b, -1)
        inter = (p * t).sum(1)
        dice = (2 * inter + 1e-6) / (p.sum(1) + t.sum(1) + 1e-6)
        prob = torch.sigmoid(cls_logits).reshape(-1)

        for i in range(b):
            per_sample.append({
                "dice": float(dice[i]),
                "true_label": int(labels[i].item()),
                "pred_prob": float(prob[i]),
                "gt_px": int(t[i].sum().item()),
                "pred_px": int(p[i].sum().item()),
            })

    return seg_meter, cls_meter, per_sample


# ============================================================================
# VIZUALIZACIJE
# ============================================================================

@torch.no_grad()
def plot_predictions(model, dataset, indices, device, out_path,
                     seg_threshold=0.5, cls_threshold=0.5, n=6):
    """
    Slika | stvarna maska | predikcija | overlay, za n uzoraka.

    Uzorci se biraju RAVNOMJERNO kroz split, ne prvih n. Indeksi su sortirani
    pa su prvi uzorci uvijek iz istog dijela dataseta — kod CBIS-a su to redom
    kalcifikacije, na kojima je model najslabiji. Slika bi tada davala lazno
    losu sliku modela koji na masama radi bitno bolje.
    """
    indices = list(indices)
    if not indices:
        return
    if len(indices) > n:
        stride = len(indices) / n
        indices = [indices[int(i * stride)] for i in range(n)]
    n = len(indices)

    fig, axes = plt.subplots(n, 4, figsize=(16, 3.9 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for r, idx in enumerate(indices):
        img_t, mask_t, lbl_t = dataset[idx]
        seg_logits, cls_logits = model(img_t[None].to(device))
        prob = torch.sigmoid(seg_logits.float())[0, 0].cpu().numpy()
        pred = (prob > seg_threshold).astype(np.float32)
        cls_p = float(torch.sigmoid(cls_logits.float())[0])

        img = img_t[0].numpy()
        gt = mask_t[0].numpy()

        inter = (pred * gt).sum()
        dice = (2 * inter + 1e-6) / (pred.sum() + gt.sum() + 1e-6)

        true_name = "MALIGNO" if lbl_t.item() == 1 else "benigno"
        pred_name = "MALIGNO" if cls_p > cls_threshold else "benigno"
        ok = (cls_p > cls_threshold) == (lbl_t.item() == 1)

        axes[r, 0].imshow(img, cmap="gray", vmin=0, vmax=1)
        axes[r, 0].set_title(f"Slika — stvarno: {true_name}", fontsize=10)

        axes[r, 1].imshow(gt, cmap="hot", vmin=0, vmax=1)
        axes[r, 1].set_title(f"Stvarna maska ({int(gt.sum())} px)", fontsize=10)

        axes[r, 2].imshow(prob, cmap="hot", vmin=0, vmax=1)
        axes[r, 2].set_title(f"Predikcija — Dice {dice:.3f}", fontsize=10)

        ov = np.stack([img] * 3, axis=-1)
        ov[gt > 0.5] = [0.0, 1.0, 0.0]          # zelena = stvarna
        ov[pred > 0.5] = [1.0, 0.0, 0.0]        # crvena = predikcija
        both = (gt > 0.5) & (pred > 0.5)
        ov[both] = [1.0, 1.0, 0.0]              # zuta = poklapanje
        axes[r, 3].imshow(np.clip(ov, 0, 1))
        axes[r, 3].set_title(
            f"{'OK' if ok else 'GRESKA'} — klas: {pred_name} (p={cls_p:.2f})",
            fontsize=10, color="green" if ok else "red", fontweight="bold")

        for c in range(4):
            axes[r, c].axis("off")

    fig.suptitle("zelena = stvarna lezija   crvena = predikcija   zuta = poklapanje",
                 fontsize=12, y=0.998)
    plt.tight_layout()
    plt.savefig(out_path, dpi=105, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] {out_path}")


def plot_roc_and_confusion(cls_meter, threshold, out_path):
    y = np.array(cls_meter.trues)
    p = np.array(cls_meter.probs)
    res = cls_meter.compute(threshold=threshold)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    fpr, tpr = roc_curve_points(y, p)
    ax1.plot(fpr, tpr, linewidth=2.2, label=f"AUC = {res['auc']:.4f}")
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.4, label="nasumicno (0.50)")
    ax1.scatter([1 - res["specificity"]], [res["sensitivity"]], color="red",
                zorder=5, s=70, label=f"prag {threshold:.2f}")
    ax1.set_xlabel("1 - specificnost (lazno pozitivni)")
    ax1.set_ylabel("osjetljivost (nadjeni tumori)")
    ax1.set_title("ROC kriva — klasifikacija", fontweight="bold")
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.3)

    cm = np.array([[res["tn"], res["fp"]], [res["fn"], res["tp"]]])
    ax2.imshow(cm, cmap="Blues")
    total = max(cm.sum(), 1)
    for i in range(2):
        for j in range(2):
            ax2.text(j, i, f"{int(cm[i, j])}\n{cm[i, j] / total * 100:.1f}%",
                     ha="center", va="center", fontsize=14, fontweight="bold",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax2.set_xticks([0, 1], ["benigno", "maligno"])
    ax2.set_yticks([0, 1], ["benigno", "maligno"])
    ax2.set_xlabel("predikcija")
    ax2.set_ylabel("stvarno")
    ax2.set_title(f"Matrica konfuzije (prag {threshold:.2f})\n"
                  f"sens={res['sensitivity']:.3f}  spec={res['specificity']:.3f}",
                  fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] {out_path}")


def print_report(seg, cls, dataset_name, split_name, n):
    print(f"\n{'=' * 72}")
    print(f"  REZULTATI — {dataset_name}  |  split: {split_name}  |  {n} uzoraka")
    print(f"{'=' * 72}")
    print("  SEGMENTACIJA")
    print(f"    Dice (globalni) : {seg['dice']:.4f}   <- glavna metrika")
    print(f"    Dice (po slici) : {seg['dice_per_img']:.4f} +- {seg['dice_std']:.4f}")
    print(f"    IoU             : {seg['iou']:.4f}")
    print(f"    Preciznost      : {seg['precision']:.4f}  (od oznacenog, koliko tacno)")
    print(f"    Odziv           : {seg['recall']:.4f}  (od stvarne lezije, koliko nadjeno)")
    print("\n  KLASIFIKACIJA (benigno / maligno)")
    print(f"    Tacnost         : {cls['accuracy']:.4f}")
    print(f"    AUC             : {cls['auc']:.4f}   <- glavna metrika")
    print(f"    Osjetljivost    : {cls['sensitivity']:.4f}  (nadjeni maligni)")
    print(f"    Specificnost    : {cls['specificity']:.4f}  (tacno prepoznati benigni)")
    print(f"    Preciznost      : {cls['precision']:.4f}")
    print(f"    F1              : {cls['f1']:.4f}")
    print(f"    Balansirana tac.: {cls['balanced_accuracy']:.4f}")
    print(f"    Prag            : {cls['threshold']:.3f}")
    print(f"    TP={int(cls['tp'])}  TN={int(cls['tn'])}  "
          f"FP={int(cls['fp'])}  FN={int(cls['fn'])}")
    print(f"{'=' * 72}\n")


# ============================================================================
# GLAVNA
# ============================================================================

def main():
    p = argparse.ArgumentParser(
        description="Evaluacija UNet modela (segmentacija + klasifikacija)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", required=True, help="putanja do best_model.pth")
    p.add_argument("--dataset", choices=["cbis", "lidc", "mixed"], default=None,
                   help="podrazumijevano: onaj na kojem je model treniran")
    p.add_argument("--split", choices=["test", "val", "train", "all"], default="test")
    p.add_argument("--cbis-root", default=None)
    p.add_argument("--abnormality", choices=["all", "mass", "calc"], default=None,
                   help="podrazumijevano: isti filter kao pri treningu (iz checkpointa)")
    p.add_argument("--lidc-image", default=None)
    p.add_argument("--lidc-mask", default=None)
    p.add_argument("--lidc-meta", default=None)
    p.add_argument("--seg-threshold", type=float, default=0.5)
    p.add_argument("--cls-threshold", type=float, default=None,
                   help="podrazumijevano: prag odabran na validaciji pri treningu")
    p.add_argument("--tune-threshold", action="store_true",
                   help="ponovo trazi optimalni prag NA OVOM skupu "
                        "(optimisticno — samo za analizu, ne za izvjestavanje)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--n-viz", type=int, default=6)
    p.add_argument("--out-dir", default=None, help="podrazumijevano: pored modela")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()

    device = get_device(prefer_cuda=not a.cpu)
    model, cfg, ckpt = load_checkpoint(a.model, device)

    # --- dataset ----------------------------------------------------------
    trained_on = cfg.dataset
    eval_cfg = TrainConfig(**{k: v for k, v in cfg.__dict__.items()
                              if k in TrainConfig.__dataclass_fields__})
    if a.dataset:
        eval_cfg.dataset = a.dataset
    # Filter tipa lezije se podrazumijevano NASLJEDJUJE iz checkpointa —
    # indeksi splita se odnose na filtrirani dataset, pa bi drugi filter
    # znacio da evaluiramo sasvim druge uzorke nego sto mislimo.
    if a.abnormality:
        if a.abnormality != eval_cfg.abnormality:
            print(f"[UPOZORENJE] model je treniran sa abnormality="
                  f"'{eval_cfg.abnormality}', a trazis '{a.abnormality}' — "
                  f"indeksi splita iz checkpointa vise ne vrijede, "
                  f"koristim SVE uzorke")
        eval_cfg.abnormality = a.abnormality
    cross = eval_cfg.dataset != trained_on
    if cross:
        print(f"\n[CROSS-DATASET] model treniran na '{trained_on}', "
              f"evaluira se na '{eval_cfg.dataset}'")
        print("                mjeri se generalizacija — ocekuj slabije brojke\n")

    cbis_paths = CBISPaths(root=a.cbis_root) if a.cbis_root else None
    lidc_paths = None
    if a.lidc_image or a.lidc_mask or a.lidc_meta:
        base = LIDCPaths()
        lidc_paths = LIDCPaths(
            image_dir=a.lidc_image or base.image_dir,
            mask_dir=a.lidc_mask or base.mask_dir,
            meta_csv=a.lidc_meta or base.meta_csv)

    dataset = build_dataset(eval_cfg, cbis_paths, lidc_paths)
    dataset.summary()

    # --- odabir splita ----------------------------------------------------
    split_info = ckpt.get("split", {})
    if a.split == "all" or cross or a.split not in split_info:
        if a.split != "all" and cross:
            print(f"[SPLIT] drugi dataset — koristim SVE uzorke "
                  f"(split iz treninga ne vrijedi ovdje)")
        indices = list(range(len(dataset)))
        split_name = "all"
    else:
        indices = split_info[a.split]
        indices = [i for i in indices if i < len(dataset)]
        split_name = a.split
        print(f"[SPLIT] '{split_name}' iz checkpointa — {len(indices)} uzoraka")

    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=a.batch_size, shuffle=False,
                        num_workers=0, pin_memory=device.type == "cuda")

    # --- evaluacija -------------------------------------------------------
    # Isti odabir AMP tipa kao u treningu. Bez ovoga bi evaluacija mogla
    # ici kroz fp16 koji na ovom GPU-u daje NaN, pa bi isti model dobio
    # drasticno drugacije brojke nego na kraju treninga.
    amp_dtype, _ = select_amp_dtype(device, cfg.amp_dtype) if cfg.amp else (None, False)

    seg_meter, cls_meter, per_sample = run_evaluation(
        model, loader, device, amp_dtype=amp_dtype, seg_threshold=a.seg_threshold)

    seg_res = seg_meter.compute()

    cls_thr = a.cls_threshold if a.cls_threshold is not None \
        else float(ckpt.get("cls_threshold", 0.5))
    if a.tune_threshold:
        tuned, val = cls_meter.best_threshold("balanced_accuracy")
        print(f"[PRAG] podesen na OVOM skupu: {tuned:.3f} (bal_acc={val:.3f}) "
              f"— optimisticna procjena, ne prijavljivati kao rezultat")
        cls_thr = tuned
    cls_res = cls_meter.compute(threshold=cls_thr)

    print_report(seg_res, cls_res, dataset.name, split_name, len(indices))

    # --- izlaz ------------------------------------------------------------
    out_dir = Path(a.out_dir) if a.out_dir else Path(a.model).parent
    tag = f"{eval_cfg.dataset}_{split_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / f"metrics_{tag}.json").write_text(json.dumps({
        "model": str(a.model),
        "trained_on": trained_on,
        "evaluated_on": dataset.name,
        "cross_dataset": cross,
        "split": split_name,
        "n_samples": len(indices),
        "seg_threshold": a.seg_threshold,
        "cls_threshold": cls_thr,
        "threshold_tuned_on_this_set": bool(a.tune_threshold),
        "segmentation": seg_res,
        "classification": cls_res,
    }, indent=2), encoding="utf-8")
    print(f"[JSON] {out_dir / f'metrics_{tag}.json'}")

    # per-sample CSV — za trazenje najgorih slucajeva
    import csv
    csv_path = out_dir / f"per_sample_{tag}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["idx", "id", "dice", "true_label",
                                          "pred_prob", "gt_px", "pred_px"])
        w.writeheader()
        for k, (ds_idx, rec) in enumerate(zip(indices, per_sample)):
            w.writerow({"idx": ds_idx,
                        "id": dataset.ids[ds_idx] if ds_idx < len(dataset.ids) else "",
                        **rec})
    print(f"[CSV ] {csv_path}")

    plot_predictions(model, dataset, indices, device,
                     out_dir / f"predictions_{tag}.png",
                     a.seg_threshold, cls_thr, n=a.n_viz)
    plot_roc_and_confusion(cls_meter, cls_thr, out_dir / f"roc_{tag}.png")

    # Najgori slucajevi — obicno odmah pokazu problem u podacima
    worst = sorted(range(len(per_sample)), key=lambda i: per_sample[i]["dice"])[:5]
    print("\n  Najgori po Dice-u (provjeri ove slucajeve u podacima):")
    for i in worst:
        r = per_sample[i]
        ds_idx = indices[i]
        name = dataset.ids[ds_idx] if ds_idx < len(dataset.ids) else str(ds_idx)
        print(f"    idx={ds_idx:<6} {name:<28} dice={r['dice']:.4f}  "
              f"gt={r['gt_px']:>6} px  pred={r['pred_px']:>6} px")
    print()


if __name__ == "__main__":
    main()
