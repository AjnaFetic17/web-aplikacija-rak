"""
clinical_predict.py — dojka, KONACNI sistem (mase v2, kalcifikacije v4) + opcioni "blago osjetljivi" rezim za mase
=====================================================================================================================
(2026-10-11; provjera ekvivalencije check_breast_equivalence.json: 20 test snimaka x 3 rezima, S2/s1cls/s2cls identicni;
 raniji sistem (faza 2 v1) je sacuvan kao clinical_predict_v1.py)

Jedna funkcija analyze() za CLI i web API: svaki korak zove ISTE funkcije kao evaluacija
(patch_dataset.predict_tta, stage2_eval.two_stage / stage2_crop, cbis_candcls za klasifikator kandidata), a
pragovi se citaju iz <stage2>/clinical_config.json (make_clinical_config.py, sve sa validacije).

Rezimi po vrsti lezije:
  mase           standard  = faza 1 cosema (TTA) -> faza 2 v2, prag 0.5, top 3        (ev_mass_v2)
                 blago_osjetljivi (vlasnica 11.10., opciono) = standard + do 2 dodatna kandidata iz max mape 4 modela
                           faze 1 (prag 0.3, do 15) kojima klasifikator kandidata v2 da logit >= 2 i kojima centar nije
                           u okviru standardnog kandidata (ev_mass_candcls_v2: test 83,7 % nadjenih, Dice 0,515)
  kalcifikacije  standard  = faza 1 patch_calc (TTA) -> faza 2 v4 (3 kanala, isjecak 768), prag 0.5, top 10, klas. iz 3
Mapa faze 1 se kvantizuje na uint8 kao sacuvane mape u evaluaciji (stage1_dump), da bi rezultat bio identican.
Klasifikacija dojke: prosjek logita faze 1 i 2, pa prosjek CC i MLO; pragovi skrining (s90) i balansiran (Youden) sa val.

    python clinical_predict.py --out izvjestaj snimak1.dcm snimak2.dcm [--mass-mode blago_osjetljivi] [--model kombinirani]

KOMBINIRANI model (vlasnica 18.10.2026: "usvoji da radi i segmentacija i klasifikacija"): mase iz MIX v4 (jedan model za
dojku i pluca; faza 1 = MIX v4 sa sabranom prvom konvolucijom, faza 2 = ista v2), pragovi sa val iz
D:/Ajna/MIX2026/mix_v4/klinika_mase/clinical_config.json (make_clinical_config.py nad ev_mass_mix_v4.json).
MIX nije ucen na kalcifikacijama -> kalcifikacije i u kombiniranom rezimu idu iz posebnog modela v4.
Blago osjetljivi rezim je validiran samo za odvojeni model. Kopija bez MIX-a: clinical_predict_bez_mix_2026-10-18.py.
"""
import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "runs"
MODELS = {
    "mass": {"stage1": RUNS / "patch_mass_cosema" / "best_model.pth", "stage2": RUNS / "stage2_mass_v2" / "best_model.pth",
             "naziv": "masa", "boja": (0, 0, 255), "sistem": "mase v2 (ev_mass_v2)"},
    "calc": {"stage1": RUNS / "patch_calc" / "best_model.pth", "stage2": RUNS / "stage2_calc_v4_40ep" / "best_model.pth",
             "naziv": "kalcifikacije", "boja": (0, 220, 255), "sistem": "kalcifikacije v4 (ev_calc_v4)"},
}
SENS_MASS = {"maps": [RUNS / "patch_mass_cosema" / "best_model.pth", RUNS / "patch_mass_neg" / "best_model.pth",
                      RUNS / "patch_mass_r34_c" / "best_model.pth", RUNS / "patch_mass_r50b" / "best_model.pth"],
             "cls": RUNS / "candcls" / "cls_v2_best.pth", "thr_map": 0.3, "kmax": 15, "t": 2.0, "E": 2,
             "test": {"nadjeno": 0.837, "dice": 0.515, "standard_nadjeno": 0.824, "standard_dice": 0.527}}
MASS_MODES = ("standard", "blago_osjetljivi")
MIX_DIR = RUNS / "mix_v4"
MODELS_KOMB = {
    "mass": {"stage1": MIX_DIR / "best_model.pth", "stage2": RUNS / "stage2_mass_v2" / "best_model.pth",
             "config": MIX_DIR / "klinika_mase" / "clinical_config.json",
             "naziv": "masa", "boja": (0, 0, 255), "sistem": "mase: kombinirani MIX v4 (faza 1) + faza 2 v2 (ev_mass_mix_v4)"},
    "calc": MODELS["calc"],
}
MIX_TEST = {"mase": {"S1_dice": 0.530, "S2_dice": 0.558, "AUC_po_dojci": 0.840, "promasaj": 0.297,
                     "poseban_model": {"S2_dice": 0.527, "AUC_po_dojci": 0.859, "promasaj": 0.176}},
            "izvor": "D:/Ajna/MIX2026/cmp_mix_v4_cbis.json"}
MODEL_SETS = ("odvojeni", "kombinirani")


def models_for(model="odvojeni"):
    return MODELS_KOMB if model == "kombinirani" else MODELS


def config_path(t, model="odvojeni"):
    e = models_for(model)[t]
    return e.get("config", e["stage2"].parent / "clinical_config.json")
LIMITS = ("Validirano samo na CBIS-DDSM (skenirani film). Nije dijagnoza — alat za drugo misljenje. "
          "Na drugim uredjajima tacnost nije mjerena.")
sig = lambda x: float(1.0 / (1.0 + np.exp(-x)))


def load_dicom(path):
    import pydicom
    ds = pydicom.dcmread(str(path), force=True)
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{path}: ocekivan 2D snimak, dobijeno {arr.shape}")
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr
    return arr, ds


def side_and_view(path, ds):
    lat = str(getattr(ds, "ImageLaterality", "") or getattr(ds, "Laterality", "")).upper()
    view = str(getattr(ds, "ViewPosition", "")).upper()
    text = f"{path} {getattr(ds, 'PatientID', '')} {getattr(ds, 'SeriesDescription', '')}".upper()
    if lat not in ("L", "R"):
        m = re.search(r"(?<![A-Z])(LEFT|RIGHT)(?![A-Z])", text); lat = m.group(1)[0] if m else "?"
    if view not in ("CC", "MLO"):
        m = re.search(r"(?<![A-Z])(CC|MLO)(?![A-Z])", text); view = m.group(1) if m else "?"
    return {"L": "LEFT", "R": "RIGHT"}.get(lat, "?"), view


def preprocess(raw, hires_long=2048):
    """Kao prepare_cbis / prepare_native / prepare_native_raw: (hires 2048 CLAHE, nativna CLAHE, nativna bez CLAHE)."""
    from preprocessing import Letterbox, apply_clahe, normalize_in_roi, segment_breast
    breast = segment_breast(raw); norm = normalize_in_roi(raw, breast); img01 = apply_clahe(norm, breast, clip_limit=2.0)
    u8 = lambda x: np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)
    lb = Letterbox(raw.shape, target_size=hires_long, pad=False)
    return u8(lb.apply_image(img01)), u8(img01), u8(norm)


_CACHE = {}
_MREZE = {}   # (putanja, uredjaj) -> model: svaki checkpoint u memoriji samo jednom, za sve kombinacije postavki


def _mreza(path, dev):
    from evaluate import load_checkpoint
    k = (str(path), str(dev))
    if k not in _MREZE:
        _MREZE[k] = load_checkpoint(str(path), dev)
    return _MREZE[k]


def load_models(dev, types, mass_mode="standard", model="odvojeni"):
    load_checkpoint = _mreza   # ranije je svaka kombinacija (vrste, rezim) ucitavala svoju kopiju istih modela
    if model == "kombinirani" and mass_mode != "standard":
        raise ValueError("blago osjetljivi rezim postoji samo za odvojeni model")
    MS = models_for(model)
    key = (str(dev), tuple(types), mass_mode, model)
    if key in _CACHE:
        return _CACHE[key]
    M = {}
    for t in types:
        m2, _, ck = load_checkpoint(str(MS[t]["stage2"]), dev)
        m2._crop = ck.get("crop", 512); m2._channels = ck.get("in_channels", 1)
        M[t] = {"cfg": json.loads(config_path(t, model).read_text()),
                "m1": load_checkpoint(str(MS[t]["stage1"]), dev)[0], "m2": m2}
    if "mass" in types and mass_mode == "blago_osjetljivi":
        import torch
        import cbis_candcls as CC
        M["mass"]["extra_m1"] = [load_checkpoint(str(p), dev)[0] for p in SENS_MASS["maps"][1:]]
        k = (str(SENS_MASS["cls"]), str(dev))
        if k not in _MREZE:
            cm = CC.build_cls(); cm.load_state_dict(torch.load(SENS_MASS["cls"], map_location="cpu", weights_only=False)["model"])
            _MREZE[k] = cm.to(dev).eval()
        M["mass"]["cls"] = _MREZE[k]
    _CACHE[key] = M
    return M


def quant(seg_logit):
    """Mapa faze 1 kao u stage1_dump (uint8) -> [0,1]."""
    p = 1.0 / (1.0 + np.exp(-seg_logit))
    return np.clip(p * 255 + 0.5, 0, 255).astype(np.uint8).astype(np.float32) / 255.0


def paste(canvas, prob, box, sy, sx):
    H, W = canvas.shape
    hy0, hx0 = int(round(box[0] / sy)), int(round(box[2] / sx))
    hh, ww = max(1, int(round((box[1] - box[0]) / sy))), max(1, int(round((box[3] - box[2]) / sx)))
    pr = cv2.resize(prob, (ww, hh), interpolation=cv2.INTER_LINEAR)
    cy0, cx0, cy1, cx1 = max(0, hy0), max(0, hx0), min(H, hy0 + hh), min(W, hx0 + ww)
    if cy1 > cy0 and cx1 > cx0:
        canvas[cy0:cy1, cx0:cx1] = np.maximum(canvas[cy0:cy1, cx0:cx1], pr[cy0 - hy0:cy1 - hy0, cx0 - hx0:cx1 - hx0])


def analyze_image(raw, dev, types=("mass", "calc"), mass_mode="standard", amp=None, model="odvojeni"):
    """Jedan snimak -> po vrsti: canvas (vjerovatnoca faze 2 na HiRes mrezi), maska, logiti, dodatni kandidati."""
    from patch_dataset import predict_tta
    from stage2 import components, crop_box, side_for, make_input, CROP
    from stage2_eval import two_stage, stage2_crop
    M = load_models(dev, types, mass_mode, model); hires, native, native_raw = preprocess(raw); out = {"hires": hires}
    for t in types:
        c, m1, m2 = M[t]["cfg"], M[t]["m1"], M[t]["m2"]
        seg1, cls1 = predict_tta(m1, hires, device=dev, amp_dtype=amp); pm = quant(seg1)
        nat = (native, native_raw) if m2._channels == 3 else native
        canvas, cls2, conf, boxes = two_stage(m2, pm, nat, dev, amp, c["context"], c["min_side"], c["det_threshold"], c["topk"], c.get("cls_topk"))
        r = {"cls1": float(cls1), "cls2": float(cls2), "conf": float(conf), "extra": []}
        if t == "mass" and mass_mode == "blago_osjetljivi":
            import torch
            import cbis_candcls as CC
            pms = [pm] + [quant(predict_tta(mm, hires, device=dev, amp_dtype=amp)[0]) for mm in M[t]["extra_m1"]]
            pmax = np.max(np.stack(pms), 0)
            refc = CC.cands_for(pm, np.zeros(pm.shape, bool), native.shape, c["det_threshold"], c["topk"])
            cand = CC.cands_for(pmax, np.zeros(pm.shape, bool), native.shape, SENS_MASS["thr_map"], SENS_MASS["kmax"])
            if cand:
                crops = np.stack([cv2.resize(np.clip(make_input(native, q["nb"], CROP, 1) * 255 + 0.5, 0, 255).astype(np.uint8),
                                             (CC.SZ, CC.SZ), interpolation=cv2.INTER_AREA) for q in cand])
                lg = CC.predict(M[t]["cls"], crops, dev)
                extra = [q for q, l in zip(cand, lg) if l >= SENS_MASS["t"] and not CC.inside_ref(q, refc)][:SENS_MASS["E"]]
                sy, sx = native.shape[0] / pm.shape[0], native.shape[1] / pm.shape[1]
                for q in extra:
                    seg, _ = stage2_crop(m2, make_input(native, q["nb"], m2._crop, 1), dev, amp)
                    p = 1.0 / (1.0 + np.exp(-seg))
                    if p.shape[0] != CROP:
                        p = cv2.resize(p, (CROP, CROP), interpolation=cv2.INTER_AREA)
                    paste(canvas, p, q["nb"], sy, sx); r["extra"].append({"okvir_nativno": q["nb"], "logit_klasifikatora": float(lg[cand.index(q)])})
        r["canvas"] = canvas; r["mask"] = (canvas > c["seg_threshold"]).astype(np.uint8); r["logit"] = (r["cls1"] + r["cls2"]) / 2
        out[t] = r
    return out


def breast_report(per_image, types, mode="skrining", dev=None, mass_mode="standard", model="odvojeni"):
    """per_image: lista (side, rezultat analyze_image) -> klasifikacija po dojci sa pragovima sa val."""
    M = load_models(dev, types, mass_mode, model); rep = {}
    for side in sorted({s for s, _ in per_image}):
        rep[side] = {}
        for t in types:
            ls = [r[t]["logit"] for s, r in per_image if s == side]; l = float(np.mean(ls)); c = M[t]["cfg"]
            thr = c["cls_logit_threshold_sens90" if mode == "skrining" else "cls_logit_threshold_balanced"]
            rep[side][t] = {"n_views": len(ls), "malignancy_score": round(sig(l), 3), "suspicious": bool(l >= thr), "prag": round(sig(thr), 3)}
    return rep


def main():
    from config import get_device, select_amp_dtype
    p = argparse.ArgumentParser(description="Dvofazni UNet za dojku: mase v2 i kalcifikacije v4")
    p.add_argument("dicoms", nargs="*"); p.add_argument("--dir"); p.add_argument("--out", required=True)
    p.add_argument("--types", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--mode", choices=["skrining", "balansiran"], default="skrining")
    p.add_argument("--mass-mode", choices=MASS_MODES, default="standard")
    p.add_argument("--model", choices=MODEL_SETS, default="odvojeni")
    a = p.parse_args()
    files = [Path(f) for f in a.dicoms] + (sorted(Path(a.dir).rglob("*.dcm")) if a.dir else [])
    if not files:
        p.error("nijedan DICOM nije zadan")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = get_device(verbose=False); amp, _ = select_amp_dtype(dev, "auto", verbose=False)
    images, per = [], []
    for f in files:
        raw, ds = load_dicom(f); side, view = side_and_view(f, ds)
        res = analyze_image(raw, dev, a.types, a.mass_mode, amp, a.model); per.append((side, res))
        ov = cv2.cvtColor(res["hires"], cv2.COLOR_GRAY2BGR); rec = {"name": f"{side}_{view}", "file": str(f), "side": side, "view": view}
        for t in a.types:
            r = res[t]; cnts, _ = cv2.findContours(r["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ov, cnts, -1, models_for(a.model)[t]["boja"], 3)
            cv2.imwrite(str(out / f"{rec['name']}_{t}_mask.png"), r["mask"] * 255)
            rec[t] = {"found": bool(r["mask"].any()), "n_regions": len(cnts), "stage2_confidence": round(r["conf"], 3),
                      "malignancy_logit": round(r["logit"], 4), "malignancy_score": round(sig(r["logit"]), 3),
                      "dodatni_kandidati(blago_osjetljivi)": r["extra"]}
        cv2.imwrite(str(out / f"{rec['name']}_overlay.png"), ov); images.append(rec)
    report = {"mode": a.mode, "mass_mode": a.mass_mode, "model": a.model, "sistem": {t: models_for(a.model)[t]["sistem"] for t in a.types},
              "limitations": LIMITS, "images": images, "breasts": breast_report(per, a.types, a.mode, dev, a.mass_mode, a.model)}
    if a.model == "kombinirani":
        report["kombinirani_test(CBIS)"] = MIX_TEST
    if a.mass_mode == "blago_osjetljivi":
        report["blago_osjetljivi_test(CBIS)"] = SENS_MASS["test"]
    (out / "izvjestaj.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["breasts"], indent=1))


if __name__ == "__main__":
    main()
