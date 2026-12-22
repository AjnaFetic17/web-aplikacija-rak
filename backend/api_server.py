"""
api_server.py — Flask backend (+ React frontend u frontend/): modeli se ucitaju JEDNOM, svaki zahtjev posalje
sliku i dobije JSON + PNG sa ocrtanom lezijom (base64).

Pokretanje (CPU radi odmah sa obicnim pythonom; za GPU treba flask u virtEnv-u):
    python -B api_server.py                 # http://127.0.0.1:5050
    python -B api_server.py --device cuda --port 5050
    --device auto (podrazumijevano): cuda ako postoji, pa Apple GPU (mps) ako prodje probu, inace cpu.
    Ako analiza na mps-u pukne, server je ponovi na CPU i ostaje na CPU.

ENDPOINTI
  GET  /api/health                         koji modeli su spremni
  GET  /api/modeli                         sistemi, radne tacke i izmjereni rezultati na testu (iz eval JSON-a)
  POST /api/dojka        form-data: files=<1..4 mamograma (.dcm/.png/.jpg)>, mode=skrining|balansiran, rezim_mase=standard|blago_osjetljivi,
                                    types=mass,calc, model=odvojeni|kombinirani (kombinirani -> 501)
  POST /api/ct           form-data: file=<.zip sa DICOM serijom CT-a>, mode=standardni|osjetljiv|vrlo_osjetljiv
  POST /api/pluca-presjek form-data: file=<jedan presjek kao PNG/JPG>, mode=stroga|standardna|osjetljiva,
                                    model=odvojeni|kombinirani (kombinirani -> 501)
  POST /api/poslovi/<vrsta>               vrsta = dojka | ct | pluca-presjek; ista polja kao gore, ali odmah
                                          vraca {"posao": id} i radi u pozadini (za ekran cekanja)
  GET  /api/poslovi/<id>                   stanje posla: u_redu | radi | gotovo | greska (+ rezultat)
  GET  /                                   frontend (frontend/dist), ako je izgradjen

Odgovor: {"ok": true, "izvjestaj": {...}, "slike": {"ime.png": "<base64>"}, "upozorenja": [...]}

Obrada je ISTA kao u provjerenim skriptama (clinical_predict.py za dojku, clinical_predict_ct.py za
CT, clinical_predict_png.py za PNG presjek pluca), koje su provjerene prema evaluaciji — API samo
poziva njihove funkcije (CT: check_ct_equivalence_fpr_union.py, PNG: check_png_equivalence.json).
"""
import os, sys, io, gc, json, time, uuid, base64, zipfile, tempfile, threading, argparse
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")       # op koji mps nema ide na CPU umjesto greske
from pathlib import Path
import numpy as np
import cv2
import torch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]                     # korijen repoa
CBIS = ROOT / "backend" / "cbis"
LIDC = ROOT / "backend" / "lidc"
for p in (CBIS, LIDC):
    sys.path.insert(0, str(p))

from flask import Flask, request, jsonify, send_from_directory   # noqa: E402

DIST = ROOT / "frontend" / "dist"
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024          # CT zip do 1 GB
LOCK = threading.Lock()                                          # jedan zahtjev na modelu u isto vrijeme
STATE = {"device": "cpu", "proces": True, "breast": None, "ct": None, "png": None}
JOBS, JOBS_LOCK = {}, threading.Lock()                           # poslovi u pozadini (u memoriji)
KOMB_NAPOMENA = {"status": "u radu nije usvojen (hipoteza H4 nije prihvacena); prikazuje se radi poredjenja",
                 "model": "MIX v4: jedan ResNet34-UNet za dojku i pluca (3 kanala), pragovi sa validacije"}
TRAJANJE_CPU_S = {"dojka": 300, "ct": 420, "pluca-presjek": 15}  # okvirno trajanje na CPU, za ekran cekanja


def b64png(img):
    ok, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf.tobytes()).decode("ascii")


def poly(c):
    """Kontura -> poligon za interfejs; sitna regija (1–2 tacke) postaje njen okvir, da nijedna ne nestane."""
    a = cv2.approxPolyDP(c, 1.0, True)[:, 0, :]
    if len(a) >= 3:
        return a.tolist()
    x, y, w, h = cv2.boundingRect(c)
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def trajanje(kind, a):
    """Okvirno trajanje na CPU; blago osjetljivi rezim mase dodaje 3 prolaza faze 1 i klasifikator kandidata."""
    if kind != "dojka":
        return TRAJANJE_CPU_S[kind]
    # izmjereno 11.10.2026 (CPU, mase v2 + kalc v4): 2 snimka, obje vrste, blago osjetljivi = 1005 s sa ucitavanjem modela
    po_snimku = 330 if len(a["types"]) == 2 else 180
    if a["mass_mode"] == "blago_osjetljivi" and "mass" in a["types"]:
        po_snimku += 120
    return 100 + po_snimku * len(a["files"])


def fail(msg, code=400):
    return jsonify({"ok": False, "greska": msg}), code


# ============================================================================ DOJKA
class BreastService:
    """Dvofazni UNet za mase i kalcifikacije (clinical_predict.py), modeli u memoriji."""

    def __init__(self, dev):
        import clinical_predict as CP
        from config import select_amp_dtype
        from evaluate import load_checkpoint
        self.CP, self.dev = CP, dev
        self.amp, _ = select_amp_dtype(dev, "auto", verbose=False)
        self.M = {}
        # konacni modeli (mase v2, kalc v4, rezim mase): clinical_predict.py sa analyze_image/breast_report;
        # modele ucitava i kesira sam modul (CP._CACHE), pa se ovdje nista ne ucitava
        self.nov = hasattr(CP, "analyze_image") and hasattr(CP, "breast_report")
        if self.nov:
            return
        for t, m in CP.MODELS.items():
            cfg = json.loads((m["stage2"].parent / "clinical_config.json").read_text())
            self.M[t] = {"cfg": cfg, "m1": load_checkpoint(str(m["stage1"]), dev)[0],
                         "m2": load_checkpoint(str(m["stage2"]), dev)[0]}

    def read(self, name, data):
        """DICOM (pouzdano) ili PNG/JPG (manje pouzdano: nepoznata obrada i 8 bita)."""
        warn = []
        if name.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
            arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise ValueError(f"{name}: slika se ne moze procitati")
            if arr.ndim == 3:
                arr = cv2.cvtColor(arr[..., :3], cv2.COLOR_BGR2GRAY)
            warn.append(f"{name}: ulaz nije DICOM — obrada i bitna dubina slike su nepoznati, pouzdanost je MANJA "
                        "nego na testu. Strana/pogled se citaju iz imena fajla (npr. LEFT_CC).")
            side, view = self.CP.side_and_view(name, type("D", (), {})())
            return arr.astype(np.float32), side, view, None, warn
        with tempfile.NamedTemporaryFile(suffix=".dcm", delete=False) as f:
            f.write(data); tmp = f.name
        raw, ds = self.CP.load_dicom(tmp)
        Path(tmp).unlink(missing_ok=True)
        side, view = self.CP.side_and_view(name, ds)
        sp = getattr(ds, "PixelSpacing", None) or getattr(ds, "ImagerPixelSpacing", None)
        return raw, side, view, (float(sp[0]) if sp else None), warn

    @torch.no_grad()
    def analyze(self, files, mode, types, mass_mode="standard", model="odvojeni"):
        if self.nov:
            return self.analyze_cp(files, mode, types, mass_mode, model)
        if mass_mode != "standard":
            raise BadRequest("blago osjetljivi rezim mase jos nije ukljucen na serveru", 501)
        from patch_dataset import predict_tta
        from stage2_eval import two_stage
        CP = self.CP; images, breasts, slike, warn = [], {}, {}, []
        for name, data in files:
            raw, side, view, mm, w = self.read(name, data); warn += w
            hires, native = CP.preprocess(raw)
            sy = native.shape[0] / hires.shape[0]; mm = mm or 0.05
            ov = cv2.cvtColor(hires, cv2.COLOR_GRAY2BGR)
            key = f"{side}_{view}"; k = 2
            while any(i["ime"] == key for i in images):
                key, k = f"{side}_{view}_{k}", k + 1
            rec = {"ime": key, "fajl": name, "strana": side, "pogled": view,
                   "slika": f"{key}.png", "sirina": int(hires.shape[1]), "visina": int(hires.shape[0])}
            slike[f"{key}.png"] = b64png(hires)                  # cist snimak; konture crta interfejs
            for t in types:
                M, c = self.M[t], self.M[t]["cfg"]
                seg1, cls1 = predict_tta(M["m1"], hires, device=self.dev, amp_dtype=self.amp)
                canvas, cls2, conf, _ = two_stage(M["m2"], 1.0 / (1.0 + np.exp(-seg1)), native, self.dev, self.amp,
                                                  c["context"], c["min_side"], c["det_threshold"], c["topk"],
                                                  c.get("cls_topk"))
                mask = (canvas > c["seg_threshold"]).astype(np.uint8)
                logit = (cls1 + cls2) / 2.0
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(ov, cnts, -1, CP.MODELS[t]["boja"], 3)
                rec[t] = {"nadjeno": bool(mask.any()), "regija": len(cnts),
                          "povrsina_mm2_priblizno": round(float(mask.sum()) * (sy * mm) ** 2, 1),
                          "pouzdanost_faze2": round(float(conf), 3), "skor_malignosti": round(CP.sig(logit), 3),
                          "konture": [poly(c) for c in cnts]}
                breasts.setdefault(side, {}).setdefault(t, []).append(logit)
            slike[f"{key}_overlay.png"] = b64png(ov)
            images.append(rec)
        out = {}
        for side, per_t in breasts.items():
            out[side] = {}
            for t, ls in per_t.items():
                c = self.M[t]["cfg"]; l = float(np.mean(ls))
                thr = c["cls_logit_threshold_sens90" if mode == "skrining" else "cls_logit_threshold_balanced"]
                ref = c["test_s90"] if mode == "skrining" else c["test_bal"]
                out[side][t] = {"snimaka": len(ls), "skor_malignosti": round(CP.sig(l), 3), "sumnjivo": bool(l >= thr),
                                "prag": round(CP.sig(thr), 3),
                                "na_CBIS_testu": {"osjetljivost": ref["sens"], "specificnost": ref["spec"],
                                                  "AUC_po_dojci": c["breast_auc_test"]}}
        return {"model": "odvojeni (dvofazni UNet po vrsti lezije)", "rezim": mode, "snimci": images,
                "dojke": out, "ogranicenja": CP.LIMITS, "boje": {"masa": "crvena", "kalcifikacije": "zuta"}}, slike, warn


    @torch.no_grad()
    def analyze_cp(self, files, mode, types, mass_mode, model="odvojeni"):
        """Isti put kao CP.main: analyze_image po snimku + breast_report po dojci (pragovi sa val)."""
        CP = self.CP; images, per_image, slike, warn = [], [], {}, []
        for name, data in files:
            raw, side, view, mm, w = self.read(name, data); warn += w
            res = CP.analyze_image(raw, self.dev, types=tuple(types), mass_mode=mass_mode, amp=self.amp, model=model)
            hires = res["hires"]; sy = raw.shape[0] / hires.shape[0]; sx = raw.shape[1] / hires.shape[1]; mm = mm or 0.05
            ov = cv2.cvtColor(hires, cv2.COLOR_GRAY2BGR)
            key = f"{side}_{view}"; k = 2
            while any(i["ime"] == key for i in images):
                key, k = f"{side}_{view}_{k}", k + 1
            rec = {"ime": key, "fajl": name, "strana": side, "pogled": view,
                   "slika": f"{key}.png", "sirina": int(hires.shape[1]), "visina": int(hires.shape[0])}
            slike[f"{key}.png"] = b64png(hires)
            for t in types:
                r = res[t]; mask = r["mask"].astype(np.uint8)
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(ov, cnts, -1, CP.MODELS[t]["boja"], 3)
                rec[t] = {"nadjeno": bool(mask.any()), "regija": len(cnts),
                          "povrsina_mm2_priblizno": round(float(mask.sum()) * (sy * mm) ** 2, 1),
                          "pouzdanost_faze2": round(float(r["conf"]), 3), "skor_malignosti": round(CP.sig(r["logit"]), 3),
                          "konture": [poly(c) for c in cnts],
                          "dodatni_kandidati": [{"okvir": [round(y0 / sy), round(y1 / sy), round(x0 / sx), round(x1 / sx)],
                                                 "vjerovatnoca": round(CP.sig(e["logit_klasifikatora"]), 3)}
                                                for e in r.get("extra", []) for y0, y1, x0, x1 in [e["okvir_nativno"]]]}
            slike[f"{key}_overlay.png"] = b64png(ov)
            images.append(rec); per_image.append((side, res))
        br = CP.breast_report(per_image, tuple(types), mode=mode, dev=self.dev, mass_mode=mass_mode, model=model)
        out = {}
        for side, per_t in br.items():
            out[side] = {}
            for t, b in per_t.items():
                c = json.loads(CP.config_path(t, model).read_text())
                ref = c["test_s90"] if mode == "skrining" else c["test_bal"]
                out[side][t] = {"snimaka": b["n_views"], "skor_malignosti": b["malignancy_score"], "sumnjivo": b["suspicious"],
                                "prag": b["prag"], "na_CBIS_testu": {"osjetljivost": ref["sens"], "specificnost": ref["spec"],
                                                                     "AUC_po_dojci": c["breast_auc_test"]}}
        rep = {"model": f"{model}: " + ", ".join(CP.models_for(model)[t]["sistem"] for t in types), "model_skup": model, "rezim": mode,
               "rezim_mase": mass_mode, "snimci": images, "dojke": out, "ogranicenja": CP.LIMITS,
               "boje": {"masa": "crvena", "kalcifikacije": "zuta"}}
        if model == "kombinirani":
            rep["kombinirani"] = {**KOMB_NAPOMENA, "mase_na_CBIS_testu": CP.MIX_TEST["mase"],
                                  "kalcifikacije": "MIX nije ucen na kalcifikacijama: kalcifikacije idu iz posebnog modela"}
        if "mass" in types and model == "odvojeni":
            s = CP.SENS_MASS["test"]
            rep["mase_na_CBIS_testu"] = ({"nadjeno": s["nadjeno"], "dice": s["dice"]} if mass_mode == "blago_osjetljivi"
                                         else {"nadjeno": s["standard_nadjeno"], "dice": s["standard_dice"]})
            rep["mase_na_CBIS_testu"]["poredjenje"] = {"standard": {"nadjeno": s["standard_nadjeno"], "dice": s["standard_dice"]},
                                                      "blago_osjetljivi": {"nadjeno": s["nadjeno"], "dice": s["dice"]}}
        return rep, slike, warn


# ============================================================================ CT
class CTService:
    """Sistem fpr_union (clinical_predict_ct.py): detektor v3 + flip, kandidati + maksimumi, faza 2 = tri modela
    ucena i na 2.5D kandidatima. API zove CT.analyze — istu funkciju kao komandna linija
    (dokaz: check_ct_equivalence_fpr_union.py)."""

    def __init__(self, dev):
        import clinical_predict_ct as CT
        self.CT, self.dev = CT, dev
        for p in ct_files(CT):
            if not Path(p).exists():
                raise FileNotFoundError(p)
        CT.load_models(dev)                                       # modeli u memoriju jednom

    def analyze(self, zip_bytes, mode, model="odvojeni"):
        CT = self.CT
        with tempfile.TemporaryDirectory() as td:
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
                z.extractall(td)
            vol, ps, ss, zs, meta = CT.load_series(td)
        with tempfile.TemporaryDirectory() as td:
            rep, rows, _ = CT.analyze(vol, ps, ss, zs, meta, mode, self.dev, td, model=model)
            slike = {r["slika"]: base64.b64encode((Path(td) / r["slika"]).read_bytes()).decode("ascii") for r in rows}
            slike["pregled.png"] = base64.b64encode((Path(td) / "pregled.png").read_bytes()).decode("ascii")
        for r in rows:                                            # isti kljucevi kao ranije u API-ju
            r["presjek"] = r.pop("presjek(1-based)")
            z = r["presjek"] - 1                                  # cist presjek (plucni prozor); krug crta interfejs
            r["slika_cista"] = f"presjek_{r['presjek']}.png"
            slike.setdefault(r["slika_cista"], b64png(CT.lung_png(vol[z])))
            r["r_px"] = round(max(6.0, r["promjer_mm_procjena"] / 2 / ps + 4), 1)
        meta = {**meta, "piksel_mm": round(float(ps), 3), "razmak_presjeka_mm": round(float(ss), 2),
                "presjeka": int(vol.shape[0]), "sirina": int(vol.shape[2]), "visina": int(vol.shape[1])}
        out = {"model": "3D UNet (fpr_union): " + rep["sistem"], "model_skup": model, "serija": meta, "rezim": mode,
                "na_LIDC_testu": rep["ocekivano_na_LIDC_testu"], "tacaka_kandidata": rep["tacaka_kandidata"],
                "prag_faze2": round(float(rep["prag_faze2(val)"]), 3), "malignost": rep.get("malignost"),
                "nodule": rows, "ogranicenja": CT.LIMITS}
        if model == "kombinirani":
            out["kombinirani"] = {**KOMB_NAPOMENA, "detekcija": "ista kao kod posebnih modela (3D sistem); kombinirani model "
                                  "daje samo procjenu malignosti pronadjenih nodula"}
        return out, slike, []


# ============================================================================ PLUCA, PNG PRESJEK
class PngService:
    """PNG2 sistem (clinical_predict_png.py): 2D detektor + zrcaljenje + faza 2, pragovi sa validacije.
    Provjera prema evaluaciji: LIDCIDRI2026pt1/check_png_equivalence.json."""

    def __init__(self, dev):
        import clinical_predict_png as P
        for p in [P.DET, P.FPR, P.EVAL] + png_mal(P):
            if not Path(p).exists():
                raise FileNotFoundError(p)
        self.P, self.dev = P, dev
        P.load_models(dev)

    def analyze(self, name, data, mode):
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError(f"{name}: slika se ne moze procitati (ocekuje se PNG ili JPG)")
        rep, vis, warn = self.P.analyze(arr, mode, self.dev)
        # presjek.png = ucitani presjek bez oznaka, da interfejs moze prikazati rezultat i poslije osvjezavanja stranice
        return ({"model": "PNG presjek (odvojeni): " + rep.pop("sistem"), **rep},
                {"nalazi.png": b64png(vis), "presjek.png": b64png(arr)}, warn)


def png_mal(P):
    return [getattr(P, k) for k in ("MAL_MODEL", "MAL_EVAL", "MAL_SAZETAK") if hasattr(P, k)]


def komb_fajlovi():
    import clinical_predict as CP, clinical_predict_ct as CT
    if not hasattr(CP, "MODELS_KOMB") or not hasattr(CT, "MIX_MODEL"):
        return None
    return [CP.MODELS_KOMB["mass"]["stage1"], CP.config_path("mass", "kombinirani"), CT.MIX_MODEL, CT.MIX_CT, CT.MIX_SAZETAK]


def komb_spreman():
    f = komb_fajlovi()
    return bool(f) and all(Path(p).exists() for p in f)


def ct_files(CT):
    S = CT.system()
    mal = [getattr(CT, k) for k in ("MAL_MODEL", "MAL_MODEL_2D", "MAL_EVAL", "MAL_SAZETAK") if hasattr(CT, k)]
    return [CT.DETS[d] for d in {d for d, _ in CT.R.CFGS[S["cfg"]]}] + [CT.FPRS[m] for m in S["fset"]] + [CT.SYS_EVAL] + mal


# ============================================================================ obrada (zajednicka za sinhrone rute i poslove)
def service(name):
    if STATE[name] is None:
        STATE[name] = {"breast": BreastService, "ct": CTService, "png": PngService}[name](torch.device(STATE["device"]))
    return STATE[name]


class BadRequest(Exception):
    def __init__(self, msg, code=400):
        super().__init__(msg); self.code = code


def pacijentkinja(name, data):
    """Oznaka pacijentkinje iz DICOM zaglavlja (PatientID / PatientName) ili iz imena fajla; None ako je nema.
    CBIS-DDSM u PatientID stavlja i stranu i pogled (npr. Mass-Test_P_00066_LEFT_CC), pa se uzima samo P_xxxxx."""
    import re
    kand = [name]
    if name.lower().endswith(".dcm"):
        try:
            import pydicom
            ds = pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True, force=True)
            kand = [str(ds.get("PatientID", "") or ""), str(ds.get("PatientName", "") or ""), name]
        except Exception:
            pass
    for k in kand:
        m = re.search(r"P_\d{3,}", k)
        if m:
            return m.group(0)
    pid = kand[0].strip() if name.lower().endswith(".dcm") else ""
    return pid or None


def parse(kind, req):
    """Procita i provjeri ulaz zahtjeva -> argumenti za run(). Greske kao BadRequest (400 / 501)."""
    model = req.form.get("model", "odvojeni")
    if model not in ("odvojeni", "kombinirani"):
        raise BadRequest("model: odvojeni|kombinirani")
    if model == "kombinirani" and kind == "pluca-presjek":
        raise BadRequest("kombinirani model (MIX v4) nije evaluiran na PNG presjeku pluca, pa se za presjek ne nudi; "
                         "radi posebni PNG sistem", 501)
    if model == "kombinirani" and not komb_spreman():
        raise BadRequest("fajlovi kombiniranog modela nisu preuzeti (python preuzmi_modele.py --sta kombinirani)", 501)
    if kind == "dojka":
        files = [(f.filename, f.read()) for f in req.files.getlist("files")]
        if not files:
            raise BadRequest("posalji bar jedan mamogram u polju 'files'")
        if len(files) > 4:
            raise BadRequest("najvise 4 snimka iste pacijentkinje")
        oznake = {}
        for name, data in files:
            oznake.setdefault(pacijentkinja(name, data), []).append(name)
        poznate = [k for k in oznake if k is not None]
        if len(poznate) > 1:
            raise BadRequest("snimci su od razlicitih pacijentkinja (" + "; ".join(
                f"{k}: {', '.join(v)}" for k, v in oznake.items() if k is not None) +
                "). Jedna analiza je za jednu pacijentkinju — posalji svaku posebno.")
        if len(files) > 1 and None in oznake and req.form.get("ista_pacijentkinja") != "1":
            raise BadRequest("za snimke " + ", ".join(oznake[None]) + " nema oznake pacijentkinje (PatientID ili P_xxxxx "
                             "u imenu), pa se ne moze provjeriti da su svi iste pacijentkinje; potvrdi to poljem "
                             "ista_pacijentkinja=1 ili posalji snimke posebno")
        mode = req.form.get("mode", "skrining")
        types = [t for t in req.form.get("types", "mass,calc").split(",") if t]
        mass_mode = req.form.get("rezim_mase", "standard")
        if mode not in ("skrining", "balansiran") or not types or not set(types) <= {"mass", "calc"}:
            raise BadRequest("mode: skrining|balansiran, types: mass,calc")
        if mass_mode not in ("standard", "blago_osjetljivi"):
            raise BadRequest("rezim_mase: standard|blago_osjetljivi")
        if model == "kombinirani" and mass_mode != "standard":
            raise BadRequest("blago osjetljivi rezim mase postoji samo za posebne modele")
        return {"files": files, "mode": mode, "types": types, "mass_mode": mass_mode, "model": model}
    f = req.files.get("file")
    if kind == "ct":
        if f is None or not f.filename.lower().endswith(".zip"):
            raise BadRequest("posalji .zip sa DICOM serijom CT-a u polju 'file'")
        mode = req.form.get("mode", "standardni")
        if mode not in ("standardni", "osjetljiv", "vrlo_osjetljiv"):
            raise BadRequest("mode: standardni|osjetljiv|vrlo_osjetljiv")
        return {"data": f.read(), "mode": mode, "model": model}
    if kind == "pluca-presjek":
        if f is None or not f.filename.lower().endswith((".png", ".jpg", ".jpeg")):
            raise BadRequest("posalji jedan presjek kao .png ili .jpg u polju 'file'")
        mode = req.form.get("mode", "standardna")
        if mode not in ("stroga", "standardna", "osjetljiva"):
            raise BadRequest("mode: stroga|standardna|osjetljiva")
        return {"name": f.filename, "data": f.read(), "mode": mode}
    raise BadRequest(f"nepoznata vrsta: {kind}", 404)


def izaberi_uredjaj(zeljeni):
    """auto: cuda, pa Apple GPU (mps) ako kratka proba sa 3D i 2D konvolucijom prodje, inace cpu."""
    if zeljeni != "auto":
        return zeljeni
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        try:
            d = torch.device("mps")
            x = torch.randn(1, 1, 16, 16, 16, device=d)
            y = torch.nn.functional.max_pool3d(torch.nn.Conv3d(1, 2, 3, padding=1).to(d)(x), 2)
            z = torch.nn.Conv2d(1, 2, 3, padding=1).to(d)(torch.randn(1, 1, 32, 32, device=d))
            float(y.sum().cpu()) + float(z.sum().cpu())
            return "mps"
        except Exception as e:                                    # noqa: BLE001
            print(f"!! Apple GPU (mps) nije prosao probu, radim na CPU: {e}", flush=True)
    return "cpu"


def oslobodi():
    """Vrati memoriju poslije analize (privremeni nizovi; na mps-u i kes grafickog cipa)."""
    gc.collect()
    if STATE["device"] == "mps":
        torch.mps.empty_cache()
    elif STATE["device"] == "cuda":
        torch.cuda.empty_cache()


def _analiza(kind, a):
    if kind == "dojka":
        return service("breast").analyze(a["files"], a["mode"], a["types"], a["mass_mode"], a.get("model", "odvojeni"))
    if kind == "ct":
        return service("ct").analyze(a["data"], a["mode"], a.get("model", "odvojeni"))
    return service("png").analyze(a["name"], a["data"], a["mode"])


def _radnik(kind, a, uredjaj, izlaz):
    """Jedna analiza u zasebnom procesu: kad proces zavrsi, operativni sistem vrati SVU memoriju.
    (U istom procesu je server poslije CT-a i dojke trajno drzao ~4,7 GB: alokator ne vraca oslobodjeno.)"""
    STATE["device"] = uredjaj
    try:
        izlaz.put(("ok", _analiza(kind, a)))
    except SystemExit as e:
        izlaz.put(("izlaz", str(e)))
    except (RuntimeError, NotImplementedError, TypeError) as e:
        import traceback; traceback.print_exc()                    # cijela greska u prozoru servera
        izlaz.put(("torch", f"{type(e).__name__}: {e}"))
    except BaseException as e:                                    # noqa: BLE001
        import traceback; traceback.print_exc()
        izlaz.put(("greska", f"{type(e).__name__}: {e}"))


def _u_procesu(kind, a, uredjaj):
    import multiprocessing as mp, queue
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    pr = ctx.Process(target=_radnik, args=(kind, a, uredjaj, q), daemon=True)
    pr.start()
    try:
        while True:                                               # rezultat se cita PRIJE join (inace zastoj na velikom odgovoru)
            try:
                return q.get(timeout=2)
            except queue.Empty:
                if not pr.is_alive():
                    return ("greska", f"proces analize je prekinut (izlazni kod {pr.exitcode}) — "
                                      "najcesce premalo RAM-a; zatvorite druge programe i pokusajte ponovo")
    finally:
        pr.join(timeout=30)
        if pr.is_alive():
            pr.kill()


def run(kind, a, pocni=None):
    """Pokrene analizu (jedna u isto vrijeme) i vrati odgovor kao dict. pocni() se zove tek kad posao
    dobije model (do tada je posao u redu). Svaka analiza radi u svom procesu (osim sa --bez-procesa)."""
    with LOCK:
        if pocni:
            pocni()
        t0 = time.time()
        if not STATE["proces"]:
            try:
                rep, slike, warn = _analiza(kind, a)
            finally:
                oslobodi()
        else:
            vrsta, val = _u_procesu(kind, a, STATE["device"])
            mps_greska = None
            if vrsta in ("torch", "greska") and STATE["device"] == "mps":
                # Apple GPU: svaka greska -> ista analiza na CPU; ako na CPU prodje, server ostaje na CPU
                mps_greska = val
                print(f"!! analiza na Apple GPU (mps) nije uspjela: {val}\n   ponavljam na CPU", flush=True)
                vrsta, val = _u_procesu(kind, a, "cpu")
                if vrsta == "ok":
                    STATE["device"] = "cpu"
            if vrsta == "izlaz":
                raise SystemExit(val)
            if vrsta in ("torch", "greska"):
                raise RuntimeError(val)
            rep, slike, warn = val
            if mps_greska:
                warn = list(warn) + [f"Apple GPU (mps) nije uspio ({mps_greska[:300]}); analiza je uradjena na CPU "
                                     "i server do ponovnog pokretanja radi na CPU."]
    rep["trajanje_s"] = round(time.time() - t0, 1)
    rep["uredjaj"] = STATE["device"]
    return {"ok": True, "izvjestaj": rep, "slike": slike, "upozorenja": warn}


def sync(kind):
    try:
        return jsonify(run(kind, parse(kind, request)))
    except BadRequest as e:
        return fail(str(e), e.code)
    except SystemExit as e:
        return fail(str(e), 422)
    except Exception as e:
        return fail(f"obrada nije uspjela: {e}", 422)


# ============================================================================ rute
@app.get("/api/health")
def health():
    import clinical_predict as CP, clinical_predict_ct as CT, clinical_predict_png as P
    ok = lambda ps: all(Path(p).exists() for p in ps)
    return jsonify({"ok": True, "uredjaj": STATE["device"],
                    "modeli": {"dojka_odvojeni": ok([m[k] for m in CP.MODELS.values() for k in ("stage1", "stage2")]),
                               "dojka_mase_blago_osjetljivi": (hasattr(CP, "analyze_image") and
                                                               ok(CP.SENS_MASS["maps"] + [CP.SENS_MASS["cls"]])),
                               "ct_3d": ok(ct_files(CT)),
                               "pluca_presjek_odvojeni": ok([P.DET, P.FPR, P.EVAL] + png_mal(P)), "kombinirani": komb_spreman()},
                    "ucitani_u_memoriju": {k: STATE[k] is not None for k in ("breast", "ct", "png")}})


def komb_modeli(r3):
    """Kombinirani model (MIX v4): izmjereno na testu, iz istih fajlova koje citaju skripte."""
    if not komb_spreman():
        return {"spreman": False, **KOMB_NAPOMENA}
    import clinical_predict as CP, clinical_predict_ct as CT
    c = json.loads(CP.config_path("mass", "kombinirani").read_text())
    sz = json.loads(CT.MIX_SAZETAK.read_text())["ct"]["standardni"]
    sv = json.loads(CT.MAL_SAZETAK.read_text())["ct"]["standardni"]
    return {"spreman": True, **KOMB_NAPOMENA,
            "mase": {"AUC_po_dojci_test": r3(c["breast_auc_test"]), "dice_test": r3(c["test_dice"]), "promasaj_test": r3(c["test_miss"]),
                     "rezimi": {"skrining": {k: r3(v) for k, v in c["test_s90"].items()},
                                "balansiran": {k: r3(v) for k, v in c["test_bal"].items()}},
                     "posebni_model": CP.MIX_TEST["mase"]["poseban_model"]},
            "ct_malignost": {"AUC_na_nadjenim_nodulima": r3(sz["point"]["auc_det"]), "n": sz["nadjenih_nodula_sa_oznakom"],
                             "posebni_modeli_AUC": r3(sv["point"]["auc_det"])}}


@app.get("/api/modeli")
def modeli():
    """Sta svaki sistem radi i sta je izmjereno na testu — citano iz istih fajlova koje koriste skripte."""
    import clinical_predict as CP, clinical_predict_ct as CT, clinical_predict_png as P
    r3 = lambda x: round(float(x), 3)
    dojka = {}
    for t, m in CP.MODELS.items():
        c = json.loads((m["stage2"].parent / "clinical_config.json").read_text())
        dojka[t] = {"faza2": m["stage2"].parent.name, "AUC_po_dojci_test": r3(c["breast_auc_test"]),
                    "rezimi": {"skrining": {k: r3(v) for k, v in c["test_s90"].items()},
                               "balansiran": {k: r3(v) for k, v in c["test_bal"].items()}},
                    "dice_test": r3(c["test_dice"]) if "test_dice" in c else None,
                    "promasaj_test": r3(c["test_miss"]) if "test_miss" in c else None}
    ev = json.loads(CT.SYS_EVAL.read_text())
    ct = {"sistem": "fpr_union", "skenova_test": ev["scans"], "CPM": r3(ev["luna16"]["cpm"]),
          "CPM_ci95": [r3(x) for x in ev["luna16_ci95"]["cpm"]],
          "rezimi": {mo: {"osjetljivost": r3(op["sens"]), "osjetljivost_ci95": [r3(x) for x in op["sens_ci95"]],
                          "lazni_po_skenu": round(op["fp_per_scan"], 2)}
                     for mo, k in CT.MODES.items() for op in [ev["operating_points(thr from val)"][f"luna16@val_thr_{k}FP"]]}}
    pe = json.loads(P.EVAL.read_text())["varijante"]["std"]
    png = {"sistem": "PNG2", "presjeka_test": pe["presjeka"], "CPM_po_presjeku": r3(pe["froc_po_presjeku"]["cpm"]),
           "CPM_ci95": [r3(x) for x in pe["ci95"]["cpm"]],
           "rezimi": {mo: {"osjetljivost": r3(op["sens"]), "osjetljivost_ci95": [r3(x) for x in op["sens_ci95"]],
                           "lazni_po_presjeku": round(op["fp_po_presjeku"], 2)}
                      for mo, k in P.MODES.items() for op in [pe["radne_tacke(thr val)"][k]]}}
    return jsonify({"ok": True, "dojka": dojka, "ct": ct, "pluca_presjek": png,
                    "kombinirani": komb_modeli(r3),
                    "napomena": "Rezultati na testnim skupovima (CBIS-DDSM, LIDC-IDRI), pragovi sa validacije. "
                                "Istrazivacki alat, ne dijagnoza."})


@app.post("/api/dojka")
def dojka():
    return sync("dojka")


@app.post("/api/ct")
def ct():
    return sync("ct")


@app.post("/api/pluca-presjek")
def pluca_presjek():
    return sync("pluca-presjek")


@app.post("/api/poslovi/<kind>")
def posao_novi(kind):
    try:
        a = parse(kind, request)
    except BadRequest as e:
        return fail(str(e), e.code)
    jid = uuid.uuid4().hex[:12]
    job = {"id": jid, "vrsta": kind, "stanje": "u_redu", "kreiran": time.time(), "pocetak": None,
           "ocekivano_s": trajanje(kind, a) if STATE["device"] == "cpu" else None}
    with JOBS_LOCK:
        for k in [k for k, j in JOBS.items() if time.time() - j["kreiran"] > 3600]:
            JOBS.pop(k)                                          # stari poslovi ne drze memoriju
        JOBS[jid] = job

    def pocni():
        job["stanje"], job["pocetak"] = "radi", time.time()

    def work():
        try:
            job["rezultat"] = run(kind, a, pocni); job["stanje"] = "gotovo"
        except SystemExit as e:
            job["greska"], job["stanje"] = str(e), "greska"
        except Exception as e:
            job["greska"], job["stanje"] = f"obrada nije uspjela: {e}", "greska"
    threading.Thread(target=work, daemon=True).start()
    return jsonify({"ok": True, "posao": jid, "stanje": job["stanje"]}), 202


@app.get("/api/poslovi/<jid>")
def posao_stanje(jid):
    job = JOBS.get(jid)
    if job is None:
        return fail("nepoznat posao (poslovi se cuvaju sat vremena)", 404)
    out = {"ok": True, "posao": jid, "vrsta": job["vrsta"], "stanje": job["stanje"], "ocekivano_s": job["ocekivano_s"],
           "proteklo_s": round(time.time() - (job["pocetak"] or job["kreiran"]), 1),
           "u_redu_ispred": sum(1 for j in JOBS.values() if j["stanje"] in ("u_redu", "radi") and j["kreiran"] < job["kreiran"])}
    if job["stanje"] == "gotovo":
        out["rezultat"] = job["rezultat"]
    if job["stanje"] == "greska":
        out["greska"] = job["greska"]
    return jsonify(out)


@app.get("/")
@app.get("/<path:path>")
def frontend(path="index.html"):
    if path.startswith("api/"):
        return fail("nepoznata ruta", 404)
    if not DIST.exists():
        return fail("frontend nije izgradjen: u frontend/ pokreni `npm install` i `npm run build`", 404)
    f = path if (DIST / path).is_file() else "index.html"
    r = send_from_directory(DIST, f)
    if f == "index.html":
        r.headers["Cache-Control"] = "no-cache"          # nova verzija interfejsa odmah, bez starog iz kesa
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps (auto: cuda, pa Apple GPU, pa cpu)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5050)   # 5000 na Macu drzi AirPlay
    ap.add_argument("--bez-procesa", action="store_true",
                    help="analiza u procesu servera (modeli ostaju ucitani, ali memorija se ne vraca)")
    a = ap.parse_args()
    STATE["device"] = izaberi_uredjaj(a.device)
    STATE["proces"] = not a.bez_procesa
    print(f"== uredjaj za analizu: {STATE['device']}", flush=True)
    app.run(host=a.host, port=a.port, threaded=True)
