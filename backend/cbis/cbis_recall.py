"""
cbis_recall.py — faza "odziv" za dvofazni UNet na CBIS-DDSM (2026-10-02)
========================================================================
Analiza promasaja v2 na testu (CPU, iz ev_mass_v2.json / ev_calc_v2.json):
  mase 42/239 promaseno: 21 faza 1 ne dodiruje leziju ni pri p > 0.3, 14 faza 1 dodiruje ali lezija ne
  udje medju 3 kandidata (prag 0.5), 7 faza 2 ima ali ispod praga; AUC na promasenim 0.68 vs 0.87.
  kalcifikacije 25/226: 14 / 7 / 4.
Kao kod pluca (recall3d): vise kandidata, bez novog treninga.
  - izvor mape faze 1: m0 = glavni model (kao v2), mean / max = prosjek / maksimum mapa VISE modela faze 1
  - prag kandidata faze 1 (det_thr) i broj kandidata (topk); klasifikacija i dalje iz top cls_topk kandidata
Za svaku sliku i (izvor, prag) faza 2 se pokrene jednom na max(topk) kandidata, a platno se "slika"
poslije k-tog kandidata za svaki k — identicno stage2_eval.two_stage (provjera: postavka v2 mora dati
iste S2 i s2cls kao referentni eval JSON).
Izbor SAMO na validaciji, kriterij unaprijed: globalni Dice faze 1+2 pri pragu izabranom na val.
Test jednom; upareno protiv referentnog evala (Dice, promasaj, AUC po dojci), klaster bootstrap 10000 po pacijentu.

  python cbis_recall.py run --stage2 runs/stage2_mass_v2/best_model.pth --maps runs/stage1_maps runs/stage1_maps_neg ...
        --native D:/Ajna/CBIS_Native_mass --hires D:/Ajna/CBIS_HiRes_mass --thrs 0.3 0.4 0.5 --ks 3 5 8 --out runs/cbis_recall_mass.json
  python cbis_recall.py select --rows runs/cbis_recall_mass.json --ref-eval runs/ev_mass_v2.json --ref-cfg "m0|0.5|3"
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from stage2 import CROP, components, crop_box, make_input, side_for
from stage2_eval import THR, stage2_crop, glob_dice, miss

NB = 10000


def stats(p, hm):
    return [(int((p > t)[hm].sum()), int(((p > t) & ~hm).sum()), int((~(p > t) & hm).sum())) for t in THR]


def combine(pms, src):
    if src == "m0":
        return pms[0]
    st = np.stack(pms)
    return st.mean(0) if src == "mean" else st.max(0)


def image_configs(model, pms, nat, hm, srcs, thrs, ks, cls_topk, dev, amp, ctx, min_side):
    """Kopija petlje iz stage2_eval.two_stage, sa snimkom platna poslije k-tog kandidata."""
    nat_n, nat_raw = nat if isinstance(nat, tuple) else (nat, None)
    out = {}
    for src in srcs:
        pm = combine(pms, src)
        H, W = pm.shape
        sy, sx = nat_n.shape[0] / H, nat_n.shape[1] / W
        s1 = stats(pm, hm)
        for thr in thrs:
            comps, lab = components(pm > thr)
            comps = sorted(comps, key=lambda c: -float(pm[lab == c[5]].sum()))[:max(ks)]
            canvas = np.zeros((H, W), np.float32)
            best_conf, best_cls, snap = -1.0, 0.0, {}
            for ci, c in enumerate(comps):
                y0, y1, x0, x1 = c[:4]
                side = side_for((y1 - y0) * sy, (x1 - x0) * sx, ctx, min_side)
                box = crop_box((y0 + y1) / 2 * sy, (x0 + x1) / 2 * sx, side, *nat_n.shape)
                x = make_input(nat_n, box, getattr(model, "_crop", CROP), getattr(model, "_channels", 1), nat_raw)
                seg, cls = stage2_crop(model, x, dev, amp)
                prob = 1.0 / (1.0 + np.exp(-seg))
                if prob.shape[0] != CROP:
                    prob = cv2.resize(prob, (CROP, CROP), interpolation=cv2.INTER_AREA)
                conf = float(prob.max())
                if ci < cls_topk and conf > best_conf:
                    best_conf, best_cls = conf, float(cls)
                hy0, hx0 = int(round(box[0] / sy)), int(round(box[2] / sx))
                hh, ww = max(1, int(round((box[1] - box[0]) / sy))), max(1, int(round((box[3] - box[2]) / sx)))
                pr = cv2.resize(prob, (ww, hh), interpolation=cv2.INTER_LINEAR)
                cy0, cx0, cy1, cx1 = max(0, hy0), max(0, hx0), min(H, hy0 + hh), min(W, hx0 + ww)
                if cy1 > cy0 and cx1 > cx0:
                    canvas[cy0:cy1, cx0:cx1] = np.maximum(canvas[cy0:cy1, cx0:cx1],
                                                          pr[cy0 - hy0:cy1 - hy0, cx0 - hx0:cx1 - hx0])
                if ci + 1 in ks:
                    snap[ci + 1] = (stats(canvas, hm), best_cls, best_conf, ci + 1)
            final = (stats(canvas, hm), best_cls, best_conf, len(comps))
            for k in ks:
                S2, bc, bf, n = snap.get(k, final)
                out[f"{src}|{thr}|{k}"] = {"S1": s1, "S2": S2, "s2cls": bc, "s2conf": bf, "n_comp": n}
    return out


def cmd_run(a):
    import torch
    from config import get_device, select_amp_dtype
    from evaluate import load_checkpoint
    from patch_dataset import PatchDataset
    dev = torch.device(a.device) if a.device else get_device(verbose=False)
    amp = select_amp_dtype(dev, "auto", verbose=False)[0] if dev.type == "cuda" else None
    model, _, ck = load_checkpoint(a.stage2, dev)
    model._crop = ck.get("crop", CROP); model._channels = ck.get("in_channels", 1)
    ctx, min_side = ck.get("context", 2.0), ck.get("min_side", 512)
    cls_topk = a.cls_topk or ck.get("cls_topk") or 3
    s1cls = json.loads((Path(a.maps[0]) / "cls.json").read_text())
    full = PatchDataset(a.hires, patch=512, mode="val", abnormality="all", verbose=False)
    meta = pd.read_csv(Path(a.hires) / "metadata.csv").set_index("file")
    srcs = ["m0"] + (["mean", "max"] if len(a.maps) > 1 else [])
    res = {"thr": THR.tolist(), "stage2": a.stage2, "maps": a.maps, "srcs": srcs, "thrs": a.thrs, "ks": a.ks,
           "cls_topk": cls_topk, "configs": {}}
    t0 = time.time()
    for split in ("val", "test"):
        idx = ck["split"][split][:a.limit] if a.limit else ck["split"][split]
        for i, j in enumerate(idx):
            rec = full.recs[int(j)]; f = rec["file"]
            pms = [np.load(Path(m) / f).astype(np.float32) / 255.0 for m in a.maps]
            hm = np.load(Path(a.hires) / "masks" / f) > 0
            nat = np.load(Path(a.native) / "images" / f, mmap_mode="r")
            if a.native_raw:
                nat = (nat, np.load(Path(a.native_raw) / "images" / f, mmap_mode="r"))
            cf = image_configs(model, pms, nat, hm, srcs, a.thrs, a.ks, cls_topk, dev, amp, ctx, min_side)
            base = {"file": f, "y": int(rec["label"]), "patient": rec["patient"], "s1cls": s1cls[f],
                    "side": "LEFT" if "_LEFT_" in meta.loc[f, "series"] else "RIGHT"}
            for key, v in cf.items():
                res["configs"].setdefault(key, {"val": [], "test": []})[split].append({**base, **v})
            if i % 50 == 0:
                print(f"  {split} {i}/{len(idx)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    Path(a.out).write_text(json.dumps(res))
    print("RECALL RUN GOTOV", len(res["configs"]), "postavki")


# ---------------------------------------------------------------- izbor na val, test jednom
def kbest(val):
    return int(np.argmax([glob_dice(val, "S2", k) for k in range(len(THR))]))


def logit(rows):
    return np.array([(r["s1cls"] + r["s2cls"]) / 2 for r in rows])


def breast_table(rows):
    d = pd.DataFrame({"pat": [r["patient"] for r in rows], "b": [r["patient"] + r["side"] for r in rows],
                      "y": [r["y"] for r in rows], "p": logit(rows)})
    return d.groupby("b").agg(pat=("pat", "first"), y=("y", "max"), p=("p", "mean"))


def summary(val, test):
    k = kbest(val)
    yv, yt = [r["y"] for r in val], [r["y"] for r in test]
    bt = breast_table(test)
    return {"seg_thr(val)": float(THR[k]), "dice_val": glob_dice(val, "S2", k), "dice_test": glob_dice(test, "S2", k),
            "miss_val": miss(val, "S2", k), "miss_test": miss(test, "S2", k),
            "auc_val": roc_auc_score(yv, logit(val)), "auc_test_image": roc_auc_score(yt, logit(test)),
            "auc_test_breast": roc_auc_score(bt.y, bt.p)}


def cmd_select(a):
    R = json.loads(Path(a.rows).read_text()); C = R["configs"]
    ref = json.loads(Path(a.ref_eval).read_text())
    # provjera: postavka referentnog evala mora dati iste brojke
    chk = {}
    if a.ref_cfg in C:
        for sp in ("val", "test"):
            rr, nn = ref[sp], C[a.ref_cfg][sp]
            assert [r["file"] for r in rr] == [r["file"] for r in nn], f"{sp}: redoslijed slika se razlikuje"
            chk[sp] = {"S2_identical_images": int(sum(r["S2"] == [list(t) for t in n["S2"]] for r, n in zip(rr, nn))),
                       "n": len(rr), "max_abs_diff_s2cls": float(max(abs(r["s2cls"] - n["s2cls"]) for r, n in zip(rr, nn)))}
    print("[PROVJERA] postavka", a.ref_cfg, "vs", a.ref_eval, json.dumps(chk))
    rows = []
    for key, d in C.items():
        s = summary(d["val"], d["test"])
        rows.append({"cfg": key, **{k: s[k] for k in ("seg_thr(val)", "dice_val", "miss_val", "auc_val")}})
    rows.sort(key=lambda r: -r["dice_val"])
    best = rows[0]["cfg"]
    if a.secondary:   # drugi (unaprijed najavljen) kriterij: najmanji promasaj na VALIDACIJI; prijavljuje se odvojeno
        best = min(rows, key=lambda r: (r["miss_val"], -r["dice_val"]))["cfg"]
        rows = sorted(rows, key=lambda r: (r["miss_val"], -r["dice_val"]))
    print("[VAL] top 5 po Dice (kriterij):"); [print("   ", r) for r in rows[:5]]
    print("[VAL] referentna postavka:", [r for r in rows if r["cfg"] == a.ref_cfg])
    val, test = C[best]["val"], C[best]["test"]
    rt, rv = ref["test"], ref["val"]
    assert [r["file"] for r in rt] == [r["file"] for r in test]
    k, kr = kbest(val), kbest(rv)
    # klaster bootstrap po pacijentu: slike i dojke istog pacijenta idu zajedno
    pat = np.array([r["patient"] for r in test]); up = np.unique(pat)
    rows_of = {p: np.nonzero(pat == p)[0] for p in up}
    bn, bo = breast_table(test), breast_table(rt)
    assert list(bn.index) == list(bo.index)
    br_of = {p: np.nonzero(bn.pat.values == p)[0] for p in up}
    mv = lambda R_, kk, ix: float(np.mean([2 * R_[i]["S2"][kk][0] / (2 * R_[i]["S2"][kk][0] + R_[i]["S2"][kk][1] + R_[i]["S2"][kk][2] + 1e-6) < 0.01 for i in ix]))
    rng = np.random.default_rng(0); acc = {"dice": [], "miss": [], "auc_breast": []}
    for _ in range(NB):
        pk = up[rng.integers(0, len(up), len(up))]
        ix = np.concatenate([rows_of[p] for p in pk]); bx = np.concatenate([br_of[p] for p in pk])
        acc["dice"].append(glob_dice(test, "S2", k, ix) - glob_dice(rt, "S2", kr, ix))
        acc["miss"].append(mv(test, k, ix) - mv(rt, kr, ix))
        yb = bn.y.values[bx]
        if len(set(yb)) == 2:
            acc["auc_breast"].append(roc_auc_score(yb, bn.p.values[bx]) - roc_auc_score(yb, bo.p.values[bx]))
    point = {"dice": glob_dice(test, "S2", k) - glob_dice(rt, "S2", kr), "miss": miss(test, "S2", k) - miss(rt, "S2", kr),
             "auc_breast": roc_auc_score(bn.y, bn.p) - roc_auc_score(bo.y, bo.p)}
    ci = {m: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for m, v in acc.items()}
    res = {"kriterij": ("SEKUNDARNI: najmanji promasaj na VALIDACIJI (osjetljivi rezim; primarni izbor je po Dice)"
                        if a.secondary else "globalni Dice faze 1+2 na VALIDACIJI (unaprijed zadan)"), "izbor(val)": rows[0],
           "provjera_ref_postavke": chk, "ref_eval": a.ref_eval, "ref_cfg": a.ref_cfg,
           "novo": summary(val, test), "referenca": summary(rv, rt), "test_slika": len(test), "test_pacijenata": len(up),
           "upareno(novo - ref)": {"point": point, "ci95": ci, "P(bolje)": {
               "dice": float(np.mean(np.array(acc["dice"]) > 0)), "miss": float(np.mean(np.array(acc["miss"]) < 0)),
               "auc_breast": float(np.mean(np.array(acc["auc_breast"]) > 0))}},
           "bootstrap": f"{NB}, klaster = pacijent", "sve_postavke_val": rows}
    sfx = "_osjetljivi" if a.secondary else ""
    out = Path(a.rows).with_name(Path(a.rows).stem + f"_eval{sfx}.json")
    out.write_text(json.dumps(res, indent=1))
    # izabrana postavka u formatu ev_*.json (za ponovni racun u radu)
    Path(a.rows).with_name(Path(a.rows).stem + f"_best{sfx}.json").write_text(
        json.dumps({"thr": R["thr"], "cfg": best, "val": val, "test": test}))
    print(json.dumps({k_: v for k_, v in res.items() if k_ != "sve_postavke_val"}, indent=1))
    print("RECALL SELECT GOTOV")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "select"])
    p.add_argument("--stage2"); p.add_argument("--maps", nargs="+"); p.add_argument("--native"); p.add_argument("--hires")
    p.add_argument("--native-raw", default=None)
    p.add_argument("--thrs", type=float, nargs="+", default=[0.3, 0.4, 0.5])
    p.add_argument("--ks", type=int, nargs="+", default=[3, 5, 8])
    p.add_argument("--cls-topk", type=int, default=None)
    p.add_argument("--secondary", action="store_true", help="izbor po najmanjem promasaju na val (osjetljivi rezim)")
    p.add_argument("--device", default=None, help="npr. cpu za test dok GPU trenira")
    p.add_argument("--limit", type=int, default=0, help="samo prvih N slika po splitu (test skripte)")
    p.add_argument("--out"); p.add_argument("--rows"); p.add_argument("--ref-eval"); p.add_argument("--ref-cfg")
    a = p.parse_args()
    {"run": cmd_run, "select": cmd_select}[a.cmd](a)
