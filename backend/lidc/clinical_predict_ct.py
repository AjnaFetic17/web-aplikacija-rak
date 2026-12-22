"""
clinical_predict_ct.py
======================
CT pluca (DICOM serija) -> pronadjene nodule -> PNG presjeka sa ocrtanim nodulama + izvjestaj.
Dodatak za citanje CT-a ("drugo misljenje").

    python -B clinical_predict_ct.py --out izvjestaj_ct  "folder/sa/dicom/serijom"
    python -B clinical_predict_ct.py --out izvjestaj_ct --mode osjetljiv  "folder"

SISTEM (od 04.10.2026 = fpr_union; prethodni: recall3d u clinical_predict_ct_recall3d.py, v2 + fpr3d_v1 u
clinical_predict_ct_v1.py), izabran na VALIDACIJI (runs/fpr_union/eval_test.json, "izbor(val)"):
  DICOM -> HU -> presjeci sortirani po z -> odsijecanje na tijelo -> izotropno 1 mm
  -> 3D detektor v3 na originalu i na slici okrenutoj lijevo-desno (prosjek mapa)
  -> kandidati: komponente (p > 0,2) + lokalni maksimumi (p >= 0,02)
  -> faza 2: prosjek logita tri modela trenirana i na 2.5D kandidatima (u48, u32, u32s3; TTA 4 flipa) -> NMS 5 mm
Svaki korak zove ISTE funkcije kao evaluacija (recall_3d.py); dokaz: check_ct_equivalence_fpr_union.py (recall3d: check_ct_equivalence_recall3d.py).
Rezimi = pragovi sa validacije; na LIDC testu (153 skena, 205 LUNA16 nodula):
  standardni     : ~0,9 laznih nalaza po skenu, nadjeno 84% nodula
  osjetljiv      : ~3,9 laznih nalaza po skenu, nadjeno 94% nodula
  vrlo_osjetljiv : ~8,1 laznih nalaza po skenu, nadjeno 95% nodula

IZLAZ (u --out)
  nodula_<k>_presjek_<z>.png   originalni presjek (plucni prozor), nodula ocrtana
  pregled.png                  maksimalna projekcija sa oznacenim nodulama
  izvjestaj.json / izvjestaj.txt   (+ kandidati.json sa --save-cands)

OGRANICENJA (pisu se u svaki izvjestaj)
- Validirano samo na LIDC-IDRI (153 test skena). Na drugim CT uredjajima i protokolima
  tacnost nije mjerena.
- Trazi nodule >= 3 mm; ne procjenjuje malignost (to je poseban model u razvoju).
- Alat za drugo misljenje, ne dijagnoza. Vjerovatnoce nisu kalibrisane; promjer je gruba procjena
  iz mape vjerovatnoce.
"""
import sys, json, argparse, time
from pathlib import Path
import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_lidc_3d as T      # noqa: E402
import fpr_3d as FP            # noqa: E402
import recall_3d as R          # noqa: E402
from prepare_lidc_iso import body_box   # noqa: E402

DETS = {m: HERE / p for m, p in R.DETS.items()}
FPRS = {m: HERE / p for m, p in {**R.FPRS, "u48": "runs/fpr3d_u48/best.pth", "u32": "runs/fpr3d_u32/best.pth",
                                   "u32s3": "runs/fpr3d_u32s3/best.pth"}.items()}
SYS_EVAL = HERE / "runs" / "fpr_union" / "eval_test.json"
MODES = {"standardni": 1, "osjetljiv": 4, "vrlo_osjetljiv": 8}      # radna tacka = lazni nalazi po skenu
LIMITS = ("Validirano samo na LIDC-IDRI (153 test skena). Trazi nodule >= 3 mm. Alat za drugo misljenje, ne "
          "dijagnoza. Na drugim uredjajima tacnost nije mjerena.")
# B/M v5 (11.10.2026, vlasnica: CT prelazi na v5 uz upozorenje): z-prosjek 3D malig3d (kocka 48 mm, iso) i 2D v4
# (malig_2d --v4: fiksni isjecak 162 px, presjeci z-2..z+2, 3 kanala), statistike z i pragovi sa val
# (runs/malig2d/kombinacija_ct_v5.json); usvojeno na nadjenim CT nodulima (runs/nodule_bm/sazetak_v5.json).
# Prethodna verzija (samo 3D): clinical_predict_ct_bm3d.py; bez B/M: clinical_predict_ct_fpr_union.py
MAL_MODEL = HERE / "runs" / "malig3d" / "best.pth"
MAL_MODEL_2D = HERE / "runs" / "malig2d" / "ct_v4_best.pth"
MAL_KOMB = HERE / "runs" / "malig2d" / "kombinacija_ct_v5.json"
MAL_EVAL = MAL_KOMB
MAL_SAZETAK = HERE / "runs" / "nodule_bm" / "sazetak_v5.json"
# KOMBINIRANI model (22.12.2026, vlasnica: kombinovani model u web aplikaciji): detekcija ista, malignost nadjenih
# nodula iz MIX v4 (jedan model za dojku i pluca, 3 kanala) istim postupkom kao evaluacija (mix3_eval.py ct ->
# lidc_full_crops.det_logits: isjecak 162 px, presjeci z-2..z+2, flip TTA); pragovi sa val (ct_test_mix4.json),
# rezultat na nadjenim test nodulima iz sazetak_mix4.json. U radu NIJE usvojen (H4; AUC 0,845 prema 0,907 za v5).
MIX_MODEL = HERE / "runs" / "mix_v4" / "best.pth"
MIX_CT = HERE / "runs" / "nodule_bm" / "ct_test_mix4.json"
MIX_SAZETAK = HERE / "runs" / "nodule_bm" / "sazetak_mix4.json"
MODEL_SETS = ("odvojeni", "kombinirani")
MAL_UPOZORENJE = ("Procjena malignosti uglavnom prati velicinu nodula; AUC {auc:.2f} na pronadjenim nodulima (LIDC test, "
                  "{n} nodula); ocjena radiologa, ne patohistologija.")


# ---------------------------------------------------------------- DICOM -> volumen (isto kao v1)
def load_series(folder):
    """Najveca CT serija u folderu -> (HU volumen (Z,Y,X) int16, razmak piksela, razmak presjeka, meta)."""
    import pydicom
    files = [p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in (".dcm", "")]
    series = {}
    for p in files:
        try:
            ds = pydicom.dcmread(str(p), stop_before_pixels=True, force=True)
        except Exception:
            continue
        if getattr(ds, "Modality", "") != "CT" or not hasattr(ds, "ImagePositionPatient"):
            continue
        series.setdefault(str(ds.SeriesInstanceUID), []).append((p, ds))
    if not series:
        raise SystemExit(f"U {folder} nema CT DICOM serije")
    uid, items = max(series.items(), key=lambda kv: len(kv[1]))
    # sortiranje po z i uklanjanje duplikata pozicije (kao pylidc)
    items.sort(key=lambda t: float(t[1].ImagePositionPatient[2]))
    seen, uniq = set(), []
    for p, ds in items:
        z = float(ds.ImagePositionPatient[2])
        if z not in seen:
            seen.add(z); uniq.append(p)
    slices, zs = [], []
    for p in uniq:
        ds = pydicom.dcmread(str(p), force=True)
        hu = ds.pixel_array.astype(np.float64) * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
        slices.append(hu.astype(np.int16)); zs.append(float(ds.ImagePositionPatient[2]))
    ds0 = pydicom.dcmread(str(uniq[0]), stop_before_pixels=True, force=True)
    ps = float(ds0.PixelSpacing[0])
    ss = float(np.median(np.diff(zs))) if len(zs) > 1 else float(getattr(ds0, "SliceThickness", 1.0))
    meta = {"series_uid": uid, "slices": len(slices), "pixel_spacing_mm": ps, "slice_spacing_mm": ss,
            "slice_thickness_mm": float(getattr(ds0, "SliceThickness", ss) or ss),
            "manufacturer": str(getattr(ds0, "Manufacturer", "")), "patient_id": str(getattr(ds0, "PatientID", ""))}
    return np.stack(slices), ps, ss, zs, meta


def to_iso(vol, ps, ss):
    """Isto kao prepare_lidc_iso.process: tijelo -> 1 mm linearno."""
    from scipy import ndimage
    box = body_box(vol)
    v = vol[box]
    f = (ss / 1.0, ps / 1.0, ps / 1.0)
    iso = ndimage.zoom(v.astype(np.float32), f, order=1).round().astype(np.int16)
    return iso, box, f


# ---------------------------------------------------------------- sistem i modeli
def system():
    """Postavka izabrana na validaciji + pragovi radnih tacaka (sve iz eval_test.json recall3d)."""
    ev = json.loads(SYS_EVAL.read_text())
    s = ev["izbor(val)"]
    fset = (s.get("modeli") or s["fpr"]).split("+")              # fpr_union: "modeli"; recall3d: "fpr"
    return {"cfg": s["cfg"], "peak_thr": s.get("peak_thr", 0.02), "fset": fset, "nms": s.get("nms", 5), "ev": ev}


_MODELS = {}


def load_models(dev):
    """Detektori potrebni izabranoj mapi + modeli faze 2; ucitavaju se jednom po uredjaju (API ih drzi u memoriji)."""
    key = str(dev)
    if key not in _MODELS:
        S = system()
        nets = {}
        for m in sorted({d for d, _ in R.CFGS[S["cfg"]]}):
            n = T.UNet3D(); n.load_state_dict(torch.load(DETS[m], map_location="cpu", weights_only=False)["model"])
            nets[m] = n.to(dev).eval()
        fnets = {}
        for m in S["fset"]:
            ck = torch.load(FPRS[m], map_location="cpu", weights_only=False)
            n = FP.FPRNet(); n.load_state_dict(ck["model"]); fnets[m] = (n.to(dev).eval(), ck.get("cube", 48))
        _MODELS[key] = (S, nets, fnets)
    return _MODELS[key]


def size_at(prob, c, r=20):
    """Gruba procjena promjera: komponenta mape (prag = pola vjerovatnoce u tacki, najvise 0,5) oko tacke,
    u kocki 41 mm. Vraca (promjer mm, lokalni prag, vjerovatnoca detektora u tacki)."""
    from scipy import ndimage
    q = [min(max(int(round(v)), 0), s - 1) for v, s in zip(c, prob.shape)]
    p = float(prob[q[0], q[1], q[2]])
    t = min(0.5, 0.5 * p) if p > 0 else 0.5
    sl = tuple(slice(max(0, v - r), v + r + 1) for v in q)
    lab, _ = ndimage.label(prob[sl] > t, structure=np.ones((3, 3, 3)))
    l_ = lab[q[0] - sl[0].start, q[1] - sl[1].start, q[2] - sl[2].start]
    vox = int((lab == l_).sum()) if l_ else 1
    return float((6 * vox / np.pi) ** (1 / 3)), t, p


# ---------------------------------------------------------------- slike
def lung_png(hu):
    import cv2
    g = np.clip((hu.astype(np.float32) + 1000) / 1400, 0, 1)            # plucni prozor [-1000, 400]
    return cv2.cvtColor((g * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def draw(vol, prob, box, f, nod, k, out):
    import cv2
    zi, yi, xi = int(round(nod["z"])), nod["y"], nod["x"]
    z0 = int(round(zi / f[0])) + box[0].start                          # originalni presjek
    z0 = min(max(z0, 0), vol.shape[0] - 1)
    img = lung_png(vol[z0])
    # kontura: mapa vjerovatnoce na tom presjeku (iso), lokalni prag, vracena na originalne piksele
    sl = (prob[min(zi, prob.shape[0] - 1)] > nod.get("thr_loc", 0.5)).astype(np.uint8)
    h = box[1].stop - box[1].start; w_ = box[2].stop - box[2].start
    m = cv2.resize(sl, (w_, h), interpolation=cv2.INTER_NEAREST)
    full = np.zeros(vol.shape[1:], np.uint8); full[box[1], box[2]] = m
    from scipy import ndimage
    lab, _ = ndimage.label(full)
    cy, cx = int(round(yi / f[1])) + box[1].start, int(round(xi / f[2])) + box[2].start
    keep = lab[min(cy, lab.shape[0] - 1), min(cx, lab.shape[1] - 1)]
    comp = (lab == keep).astype(np.uint8) if keep else np.zeros_like(full)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, (0, 0, 255), 1)
    r = int(max(6, nod["diameter_mm"] / f[1] * 0.5 + 8))
    cv2.circle(img, (cx, cy), r, (0, 220, 255), 1)
    cv2.putText(img, f"#{k} p={nod['prob']:.2f} ~{nod['diameter_mm']:.0f} mm", (max(0, cx - 60), max(12, cy - r - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
    name = f"nodula_{k}_presjek_{z0 + 1}.png"
    cv2.imwrite(str(out / name), img)
    return name, z0, cy, cx


# ---------------------------------------------------------------- analiza (CLI i API)
_MAL = {}


def mal_model(dev):
    if str(dev) not in _MAL:
        from fpr_3d import FPRNet
        import malig_2d as M2
        ck = torch.load(MAL_MODEL, map_location="cpu", weights_only=False); m = FPRNet(); m.load_state_dict(ck["model"]); m.to(dev).eval()
        m2 = M2.build(); m2.load_state_dict(torch.load(MAL_MODEL_2D, map_location="cpu", weights_only=False)["model"]); m2.to(dev).eval()
        kb = json.loads(MAL_KOMB.read_text()); sz = json.loads(MAL_SAZETAK.read_text())["ct"]["standardni"]
        _MAL[str(dev)] = (m, kb["thr_mal(val)"], sz["point"]["auc_det"], sz["nadjenih_nodula_sa_oznakom"], m2, kb)
    return _MAL[str(dev)]


def mix_model(dev):
    k = ("mix", str(dev))
    if k not in _MAL:
        import train_lidc as L
        ck = torch.load(MIX_MODEL, map_location="cpu", weights_only=False)
        m = L.build(ck["channels"]); m.load_state_dict(ck["model"]); m.to(dev).eval()
        j = json.loads(MIX_CT.read_text()); sz = json.loads(MIX_SAZETAK.read_text())["ct"]["standardni"]
        _MAL[k] = (m, ck["channels"], j["thr_mal(val)"], sz["point"]["auc_det"], sz["nadjenih_nodula_sa_oznakom"])
    return _MAL[k]


@torch.no_grad()
def mix_logit(m, ch, vol, zyx, dev):
    """Isto kao lidc_full_crops.det_logits (evaluacija MIX v4 na nalazima CT sistema)."""
    import lidc_full_crops as F
    z, y, x = zyx
    zs = range(max(0, z - F.ZK), min(vol.shape[0], z + F.ZK + 1))
    return float(np.mean(F.predict_crops(m, F._slices(vol, zs, F.fixed(y, x), ch), dev)[1]))


@torch.no_grad()
def mal_logits(m, iso, pts, dev, C=48):
    """Isto kao malig_3d.score: kocka 48 mm (iso 1 mm) oko tacke, prozor T.window, prosjek original + 3 flipa."""
    out = []
    for c in pts:
        X = torch.from_numpy(np.ascontiguousarray(T.window(T.crop(iso, np.array(c, float), size=C, fill=-1024))))[None, None].float().to(dev)
        lg = (m(X) + m(X.flip(4)) + m(X.flip(3)) + m(X.flip(2))) / 4
        out.append(float(lg.float().cpu()[0]))
    return out


def analyze(vol, ps, ss, zs, meta, mode, dev, out, save_cands=False, model="odvojeni"):
    """Cijeli sistem nad ucitanom serijom; pise PNG-ove i izvjestaj u out. Vraca (izvjestaj, redovi, tekst)."""
    import cv2
    t0 = time.time(); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    S, nets, fnets = load_models(dev)
    iso, box, f = to_iso(vol, ps, ss)
    maps = R.predict_passes(nets, iso, dev)
    parts = R.CFGS[S["cfg"]]
    prob = sum(maps[p] for p in parts) / len(parts)
    rec = R.scan_record(maps, {S["cfg"]: parts})
    rec["fpr"] = R.fpr_scores(fnets, iso, rec["pts"], dev)
    idx, sc = R.rank_points(rec, S["cfg"], S["peak_thr"], S["fset"], S["nms"])
    k_fp = MODES[mode]; ev = S["ev"]
    thr = ev["thr(val)"][f"fp{k_fp}_luna16"]; op = ev["operating_points(thr from val)"][f"luna16@val_thr_{k_fp}FP"]
    found = []
    for i, s_ in zip(idx, sc):
        if s_ > thr:
            z, y, x = rec["pts"][i]
            d, t_loc, p_det = size_at(prob, (z, y, x))
            found.append({"z": z, "y": y, "x": x, "logit": float(s_), "prob": float(1 / (1 + np.exp(-s_))),
                          "diameter_mm": d, "thr_loc": t_loc, "p_detektor": p_det})
    mls, vox = [], []
    if model == "kombinirani":
        xm, ch, mthr, mauc, mn = mix_model(dev)
        for n in found:
            zv, yv, xv = (int(round(n[k] / f[i] + box[i].start)) for i, k in enumerate(("z", "y", "x")))
            vox.append([zv, yv, xv]); mls.append(mix_logit(xm, ch, vol, (zv, yv, xv), dev))
        mal_opis = f"kombinirani MIX v4 ({ch} kanala, isjecak 162 px, 5 presjeka); u radu nije usvojen (H4)"
    else:
        mm, mthr, mauc, mn, m2, kb = mal_model(dev)
        l3 = mal_logits(mm, iso, [(n["z"], n["y"], n["x"]) for n in found], dev)
        import malig_2d as M2
        for n, a3 in zip(found, l3):                     # originalni vokseli kao u evaluaciji: round(iso / f + pomak tijela)
            zv, yv, xv = (int(round(n[k] / f[i] + box[i].start)) for i, k in enumerate(("z", "y", "x")))
            crops = [M2.crop_box_img(M2.slice_img(vol, zz, "ct"), M2.fixed_box(yv, xv))
                     for zz in range(max(0, zv - M2.ZK), min(vol.shape[0], zv + M2.ZK + 1))]
            a2 = M2.logit_of(m2, crops, dev); vox.append([zv, yv, xv])
            mls.append(((a2 - kb["mu_2d"]) / kb["sd_2d"] + (a3 - kb["mu_3d"]) / kb["sd_3d"]) / 2)
        mal_opis = "v5: z-prosjek 3D malig3d (kocka 48 mm) i 2D v4 (isjecak 162 px, 5 presjeka)"
    rows = []
    for k, (n, ml, vz) in enumerate(zip(found, mls, vox), 1):
        name, z0, cy, cx = draw(vol, prob, box, f, n, k, out)
        rows.append({"nodula": k, "vjerovatnoca": round(n["prob"], 3), "promjer_mm_procjena": round(n["diameter_mm"], 1),
                     "presjek(1-based)": z0 + 1, "z_mm": zs[z0] if z0 < len(zs) else None, "red": cy, "kolona": cx,
                     "slika": name, "vokseli_zyx": vz, "malignost_logit": round(ml, 4), "skor_malignosti": round(float(1 / (1 + np.exp(-ml))), 3),
                     "sumnjivo_maligno(s90)": bool(ml >= mthr["s90"]), "sumnjivo_maligno(youden)": bool(ml >= mthr["youden"])})
    mip = lung_png(vol.max(0))
    for r_ in rows:
        cv2.circle(mip, (r_["kolona"], r_["red"]), 10, (0, 0, 255), 2)
        cv2.putText(mip, f"#{r_['nodula']}", (r_["kolona"] + 12, r_["red"]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.imwrite(str(out / "pregled.png"), mip)
    sistem = (f"3D UNet detektor {'+'.join(sorted(nets))} (original + okrenuto lijevo-desno), kandidati "
              f"komponente + maksimumi >= {S['peak_thr']}, faza 2 = prosjek {'+'.join(S['fset'])}, NMS {S['nms']} mm")
    rep = {"serija": meta, "sistem": sistem, "rezim": mode, "model": model, "prag_faze2(val)": thr,
           "ocekivano_na_LIDC_testu": {"osjetljivost": op["sens"], "lazni_nalazi_po_skenu": op["fp_per_scan"]},
           "tacaka_kandidata": len(rec["pts"]), "nodule": rows,
           "malignost": {"model": mal_opis, "prag_s90(val)": mthr["s90"], "prag_youden(val)": mthr["youden"],
                         "auc_na_nadjenim_nodulima(test)": mauc, "n_test": mn, "upozorenje": MAL_UPOZORENJE.format(auc=mauc, n=mn)}, "trajanje_s": round(time.time() - t0, 1),
           "ogranicenja": LIMITS}
    (out / "izvjestaj.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    txt = [f"CT pluca — {meta['slices']} presjeka, piksel {ps:.2f} mm, razmak presjeka {ss:.2f} mm",
           f"Rezim: {mode} (na LIDC testu: {100 * op['sens']:.0f}% nodula uz {op['fp_per_scan']:.1f} laznih nalaza po skenu)",
           f"Pronadjeno nodula: {len(rows)}"]
    txt += [f"  #{r_['nodula']}: presjek {r_['presjek(1-based)']}, red {r_['red']}, kolona {r_['kolona']}, "
            f"~{r_['promjer_mm_procjena']} mm, vjerovatnoca {r_['vjerovatnoca']}, skor malignosti {r_['skor_malignosti']}" for r_ in rows]
    txt += ["", "MALIGNOST: " + MAL_UPOZORENJE.format(auc=mauc, n=mn)]
    txt += ["", "OGRANICENJA: " + LIMITS]
    (out / "izvjestaj.txt").write_text("\n".join(txt), encoding="utf-8")
    if save_cands:
        (out / "kandidati.json").write_text(json.dumps({**rec, "final": [[int(i), float(s_)] for i, s_ in zip(idx, sc)]}))
    return rep, rows, "\n".join(txt)


def main():
    ap = argparse.ArgumentParser(description="3D UNet: nodule na CT-u pluca (DICOM serija)")
    ap.add_argument("folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=list(MODES), default="standardni")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-cands", action="store_true", help="sacuvaj sve kandidate (za provjeru)")
    ap.add_argument("--model", choices=MODEL_SETS, default="odvojeni")
    a = ap.parse_args()
    vol, ps, ss, zs, meta = load_series(a.folder)
    _, _, txt = analyze(vol, ps, ss, zs, meta, a.mode, torch.device(a.device), a.out, a.save_cands, a.model)
    print(txt)


if __name__ == "__main__":
    main()
