"""
stage2_eval.py
==============
Cijeli sistem u dvije faze na val i test slikama, uporedjen sa samom fazom 1.

    python stage2_eval.py --stage2 runs/stage2_mass/best_model.pth \\
        --native D:/Ajna/CBIS_Native_mass --hires D:/Ajna/CBIS_HiRes_mass \\
        --stage1-maps runs/stage1_maps --out runs/stage2_eval.json

TOK PO SLICI
------------
1. mapa faze 1 (TTA, iz stage1_dump.py) -> komponente iznad det_thr
2. top-K komponenti -> isjecak iz nativne slike -> faza 2 (TTA flipovi)
3. vjerovatnoca faze 2 se vraca na HiRes mrezu (max preko isjecaka);
   ono sto faza 2 odbaci kao "nije lezija" nestaje
4. klasifikacija slike: isjecak u kojem je faza 2 najsigurnija da je lezija
5. klasifikacija dojke: prosjek CC i MLO snimka iste dojke

Pragovi se biraju na VAL, citaju na TEST. Poredjenje sa fazom 1 je upareno.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from stage2 import CROP, components, crop_box, make_input, read_crop, side_for

THR = np.round(np.arange(0.30, 0.96, 0.05), 2)
FLIPS = [(), (-1,), (-2,), (-2, -1)]


@torch.no_grad()
def stage2_crop(model, x, device, amp_dtype):
    """x: (512,512) float [0,1] -> (seg_logit (512,512), cls_logit) usrednjeno preko flipova."""
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1) if x.ndim == 3 else x[None]))[None].to(device)
    batch = torch.cat([torch.flip(t, f) if f else t for f in FLIPS])
    with torch.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
        s, c = model(batch)
    s = s.float()
    s = torch.stack([torch.flip(s[k:k + 1], f)[0, 0] if f else s[k, 0] for k, f in enumerate(FLIPS)])
    return s.mean(0).cpu().numpy(), float(c.float().mean())


def two_stage(model, pm, nat, device, amp, ctx=2.0, min_side=512, det_thr=0.5, topk=3,
              cls_topk=None):
    """
    Jezgro sistema — isto za evaluaciju i klinicku upotrebu (clinical_predict.py).

    pm  : (H, W) float [0,1] — mapa faze 1 na HiRes mrezi
    nat : (Hn, Wn) uint8 — ista slika u nativnoj rezoluciji
    model    : jedan model ili LISTA modela (ansambl); svaki moze imati svoj ulaz
               (atribut _crop, iz checkpointa), vjerovatnoce i logiti se usrednjavaju.
    cls_topk : klasifikacija se uzima samo iz prvih cls_topk kandidata (po masi faze 1).
               Kod kalcifikacija maska treba 10 kandidata, a klasifikacija je bolja iz 3.
    Vraca (canvas (H, W) vjerovatnoca faze 2, cls_logit faze 2, conf, boxes_nat)
    """
    models = model if isinstance(model, (list, tuple)) else [model]
    nat, nat_raw = nat if isinstance(nat, tuple) else (nat, None)
    H, W = pm.shape
    sy, sx = nat.shape[0] / H, nat.shape[1] / W
    comps, lab = components(pm > det_thr)
    comps = sorted(comps, key=lambda c: -float(pm[lab == c[5]].sum()))[:topk]
    canvas = np.zeros((H, W), np.float32)
    best_conf, best_cls, boxes = -1.0, 0.0, []
    cls_topk = cls_topk or topk
    for ci, c in enumerate(comps):
        y0, y1, x0, x1 = c[:4]
        side = side_for((y1 - y0) * sy, (x1 - x0) * sx, ctx, min_side)
        box = crop_box((y0 + y1) / 2 * sy, (x0 + x1) / 2 * sx, side, *nat.shape)
        boxes.append(box)
        probs, clss = [], []
        for m in models:
            x = make_input(nat, box, getattr(m, "_crop", CROP), getattr(m, "_channels", 1), nat_raw)
            seg, c_ = stage2_crop(m, x, device, amp)
            p_ = 1.0 / (1.0 + np.exp(-seg))
            probs.append(cv2.resize(p_, (CROP, CROP), interpolation=cv2.INTER_AREA)
                         if p_.shape[0] != CROP else p_)
            clss.append(c_)
        prob, cls = np.mean(probs, axis=0), float(np.mean(clss))
        conf = float(prob.max())
        if ci < cls_topk and conf > best_conf:
            best_conf, best_cls = conf, cls
        # nazad na HiRes mrezu
        hy0, hx0 = int(round(box[0] / sy)), int(round(box[2] / sx))
        hh, ww = max(1, int(round((box[1] - box[0]) / sy))), max(1, int(round((box[3] - box[2]) / sx)))
        pr = cv2.resize(prob, (ww, hh), interpolation=cv2.INTER_LINEAR)
        cy0, cx0, cy1, cx1 = max(0, hy0), max(0, hx0), min(H, hy0 + hh), min(W, hx0 + ww)
        if cy1 > cy0 and cx1 > cx0:
            canvas[cy0:cy1, cx0:cx1] = np.maximum(
                canvas[cy0:cy1, cx0:cx1], pr[cy0 - hy0:cy1 - hy0, cx0 - hx0:cx1 - hx0])
    return canvas, best_cls, best_conf, boxes


def run_image(model, rec, a, device, amp, ctx, min_side):
    f = rec["file"]
    pm = np.load(Path(a.stage1_maps) / f).astype(np.float32) / 255.0
    hm = np.load(Path(a.hires) / "masks" / f) > 0
    nat = np.load(Path(a.native) / "images" / f, mmap_mode="r")
    if getattr(a, "native_raw", None):
        nat = (nat, np.load(Path(a.native_raw) / "images" / f, mmap_mode="r"))
    canvas, best_cls, best_conf, boxes = two_stage(
        model, pm, nat, device, amp, ctx, min_side, a.det_thr, a.topk,
        getattr(a, "cls_topk", None))
    comps = boxes

    def stats(p):
        return [(int((p > t)[hm].sum()), int(((p > t) & ~hm).sum()), int((~(p > t) & hm).sum()))
                for t in THR]
    return {"file": f, "y": int(rec["label"]), "patient": rec["patient"],
            "S1": stats(pm), "S2": stats(canvas), "s2cls": best_cls,
            "s2conf": best_conf, "n_comp": len(comps)}


def glob_dice(rows, key, k, ix=None):
    S = np.array([r[key][k] for r in rows], float)
    if ix is not None:
        S = S[ix]
    tp, fp, fn = S.sum(0)
    return 2 * tp / (2 * tp + fp + fn)


def miss(rows, key, k):
    return float(np.mean([2 * a / (2 * a + b + c + 1e-6) < 0.01 for a, b, c in (r[key][k] for r in rows)]))


def main():
    from config import get_device, select_amp_dtype
    from evaluate import load_checkpoint
    from patch_dataset import PatchDataset

    p = argparse.ArgumentParser()
    p.add_argument("--stage2", required=True, nargs="+", help="jedan ili vise (ansambl)")
    p.add_argument("--ref-eval", default=None, help="stariji eval JSON za uparenu usporedbu")
    p.add_argument("--cls-topk", type=int, default=None)
    p.add_argument("--native-raw", default=None, help="za 3-kanalne modele")
    p.add_argument("--native", required=True)
    p.add_argument("--hires", required=True)
    p.add_argument("--stage1-maps", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--det-thr", type=float, default=0.5, help="prag faze 1 za kandidate")
    p.add_argument("--topk", type=int, default=3)
    a = p.parse_args()

    dev = get_device(verbose=False)
    amp, _ = select_amp_dtype(dev, "auto", verbose=False)
    models, cks = [], []
    for path in a.stage2:
        m, _, c = load_checkpoint(path, dev)
        m._crop = c.get("crop", CROP)
        m._channels = c.get("in_channels", 1)
        models.append(m); cks.append(c)
    assert all(c["split"] == cks[0]["split"] for c in cks), "modeli imaju razlicit split"
    ck = cks[0]
    model = models if len(models) > 1 else models[0]
    ctx, min_side = ck.get("context", 2.0), ck.get("min_side", 512)
    s1cls = json.loads((Path(a.stage1_maps) / "cls.json").read_text())
    full = PatchDataset(a.hires, patch=512, mode="val", abnormality="all", verbose=False)  # folder je jedne vrste
    meta = pd.read_csv(Path(a.hires) / "metadata.csv").set_index("file")

    res = {}
    for split in ["val", "test"]:
        rows = []
        for i, j in enumerate(ck["split"][split]):
            r = run_image(model, full.recs[int(j)], a, dev, amp, ctx, min_side)
            r["s1cls"] = s1cls[r["file"]]
            r["side"] = "LEFT" if "_LEFT_" in meta.loc[r["file"], "series"] else "RIGHT"
            rows.append(r)
            if i % 50 == 0:
                print(f"  {split} {i}/{len(ck['split'][split])}", flush=True)
        res[split] = rows
    Path(a.out).write_text(json.dumps({"thr": THR.tolist(), **res}))

    val, test = res["val"], res["test"]
    y = np.array([r["y"] for r in test])
    print(f"\n{'SEGMENTACIJA':<30}{'prag(val)':>10}{'Dice val':>10}{'Dice TEST':>11}{'promasaj':>10}")
    K = {}
    for key, name in [("S1", "faza 1 (sadasnji najbolji)"), ("S2", "faza 1 + faza 2")]:
        dv = [glob_dice(val, key, k) for k in range(len(THR))]
        K[key] = k = int(np.argmax(dv))
        print(f"{name:<30}{THR[k]:>10.2f}{dv[k]:>10.4f}{glob_dice(test, key, k):>11.4f}"
              f"{100 * miss(test, key, k):>9.1f}%")

    lg = lambda rows, key: np.array([r[key] for r in rows])
    cls_var = {"faza 1": lambda R: lg(R, "s1cls"), "faza 2": lambda R: lg(R, "s2cls"),
               "prosjek faza 1+2": lambda R: (lg(R, "s1cls") + lg(R, "s2cls")) / 2}
    print(f"\n{'KLASIFIKACIJA':<30}{'AUC val':>10}{'AUC TEST':>10}{'AUC dojka TEST':>16}")
    for name, fn in cls_var.items():
        auc_v = roc_auc_score([r["y"] for r in val], fn(val))
        d = pd.DataFrame({"b": [r["patient"] + r["side"] for r in test], "y": y, "p": fn(test)})
        g = d.groupby("b").agg(y=("y", "max"), p=("p", "mean"))
        print(f"{name:<30}{auc_v:>10.4f}{roc_auc_score(y, fn(test)):>10.4f}{roc_auc_score(g.y, g.p):>16.4f}")

    # Klaster bootstrap po PACIJENTU (10000): snimci istog pacijenta (CC/MLO, obje strane) nisu
    # nezavisni. Bootstrap po snimku je za v1 davao "znacajan" Dice dobitak koji po pacijentu
    # to nije (mase +0.018 [-0.001, +0.035]) — zato se uzorkuju pacijenti.
    rng = np.random.default_rng(0); n = len(test); dd, da = [], []
    pat = np.array([r["patient"] for r in test]); upat = np.unique(pat)
    rows_of = [np.nonzero(pat == p)[0] for p in upat]
    NB = 10000

    def resample():
        return np.concatenate([rows_of[j] for j in rng.integers(0, len(upat), len(upat))])
    best_cls = max(cls_var, key=lambda k: roc_auc_score([r["y"] for r in val], cls_var[k](val)))
    c2, c1 = cls_var[best_cls](test), cls_var["faza 1"](test)
    for _ in range(NB):
        ix = resample()
        dd.append(glob_dice(test, "S2", K["S2"], ix) - glob_dice(test, "S1", K["S1"], ix))
        if len(set(y[ix])) == 2:
            da.append(roc_auc_score(y[ix], c2[ix]) - roc_auc_score(y[ix], c1[ix]))
    # tacka = razlika na PUNOM test skupu (ranije je ispisivan prosjek bootstrap uzoraka; CI isti)
    pt1 = {"Dice (faza1+2 - faza1)": glob_dice(test, "S2", K["S2"]) - glob_dice(test, "S1", K["S1"]),
           f"AUC ({best_cls} - faza 1)": roc_auc_score(y, c2) - roc_auc_score(y, c1)}
    for nm, v in [("Dice (faza1+2 - faza1)", dd), (f"AUC ({best_cls} - faza 1)", da)]:
        v = np.array(v)
        print(f"{nm:<34}{pt1[nm]:+.4f}  95% CI [{np.percentile(v, 2.5):+.4f}, "
              f"{np.percentile(v, 97.5):+.4f}]  P(bolje)={np.mean(v > 0):.2f}")
    if a.ref_eval:
        ref = json.loads(Path(a.ref_eval).read_text())
        rv, rt = ref["val"], ref["test"]
        assert [r["file"] for r in rt] == [r["file"] for r in test], "test se razlikuje"
        kr = int(np.argmax([glob_dice(rv, "S2", k) for k in range(len(THR))]))
        lr_ = lambda R: np.array([(r["s1cls"] + r["s2cls"]) / 2 for r in R])
        cn, cr = lr_(test), lr_(rt)
        dd, da = [], []
        for _ in range(NB):
            ix = resample()
            dd.append(glob_dice(test, "S2", K["S2"], ix) - glob_dice(rt, "S2", kr, ix))
            if len(set(y[ix])) == 2:
                da.append(roc_auc_score(y[ix], cn[ix]) - roc_auc_score(y[ix], cr[ix]))
        print(f"\nPREMA PRETHODNOJ VERZIJI ({a.ref_eval}):")
        print(f"  prethodna: Dice {glob_dice(rt, 'S2', kr):.4f}, promasaj {100*miss(rt, 'S2', kr):.1f}%, "
              f"AUC {roc_auc_score(y, cr):.4f}")
        pt2 = {"Dice": glob_dice(test, "S2", K["S2"]) - glob_dice(rt, "S2", kr),
               "AUC (prosjek faza 1+2)": roc_auc_score(y, cn) - roc_auc_score(y, cr)}
        for nm, v in [("Dice", dd), ("AUC (prosjek faza 1+2)", da)]:
            v = np.array(v)
            print(f"  {nm:<24}{pt2[nm]:+.4f}  95% CI [{np.percentile(v, 2.5):+.4f}, "
                  f"{np.percentile(v, 97.5):+.4f}]  P(bolje)={np.mean(v > 0):.2f}")
    print("STAGE2 EVAL GOTOVA")


if __name__ == "__main__":
    main()
