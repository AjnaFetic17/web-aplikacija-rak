"""
clinical_predict_png.py
=======================
Pluca sa JEDNOG presjeka CT-a kao slike (PNG/JPG) -> nalazi nodula + slika sa oznacenim nalazima.
Isti sistem koji je usvojen za web u radu (odjeljak 7.8.6, "PNG2", D:/Ajna/PNG2026/png_det2):

  slika -> siva 0..1 (8/16 bita) -> 512 px (train_lidc_png.image_from_upload)
  -> 2D detektor (runs/png_det/det_best.pth) na slici i na slici okrenutoj lijevo-desno
  -> kandidati: komponente p > 0,05 + lokalni maksimumi p >= 0,02, NMS 5 px (png_recall.gen, postavka F)
  -> faza 2: ResNet34 na isjecku 96 x 96 oko kandidata, TTA 4 flipa (png_det2/fpr_best.pth)
  -> prijavljuje se kandidat sa logitom faze 2 iznad praga radne tacke (pragovi sa VALIDACIJE)

Svaki korak zove ISTE funkcije kao evaluacija (train_lidc_png.py, png_recall.py).
Dokaz: check_png_equivalence.py -> check_png_equivalence.json (test presjeci, isti kandidati i skorovi).

Radne tacke (eval_test.json, "thr(val)"; test: 1.732 presjeka, 232 nodula, standardni plucni prozor):
  stroga      : prag za 0,1 laznih nalaza po presjeku  -> na testu 79,3% nodula uz 0,14 laznih/presjek
  standardna  : prag za 0,25                           -> 84,5% uz 0,29
  osjetljiva  : prag za 1                              -> 89,7% uz 1,24

OGRANICENJA: validirano samo na LIDC-IDRI (prikaz u plucnom prozoru, 512 px); PNG nema HU, velicinu
piksela ni susjedne presjeke, pa se promjer ne procjenjuje; malignost se ne procjenjuje; alat za drugo
misljenje, ne dijagnoza.

    python -B clinical_predict_png.py --mode standardna presjek.png
"""
import sys, json, argparse
from pathlib import Path
import numpy as np
import cv2
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_lidc_png as T      # noqa: E402
import png_recall as PR         # noqa: E402

SYS = HERE / "runs" / "png_det2"
DET = HERE / "runs" / "png_det" / "det_best.pth"
FPR = SYS / "fpr_best.pth"
EVAL = SYS / "eval_test.json"
MODES = {"stroga": "fp0.1", "standardna": "fp0.25", "osjetljiva": "fp1.0"}
LIMITS = ["Validirano samo na LIDC-IDRI (1.732 test presjeka, 152 pacijenta), slika u plućnom prozoru, 512 px.",
          "PNG nema Hounsfieldove jedinice, veličinu piksela ni susjedne presjeke: promjer se ne procjenjuje.",
          "Procjena malignosti uglavnom prati veličinu nodula; ocjena radiologa, ne patohistologija. Vjerovatnoće nisu kalibrisane.",
          "Alat za drugo mišljenje, ne dijagnoza."]
# B/M (11.10.2026, vlasnica: PNG prikazuje B/M uz upozorenje): PNG v4 (malig_2d --v4 --kind png: fiksni isjecak 162 px
# oko nalaza), prag Youden sa val (s90 se ne koristi: na testu 48,6 % laznih), usvojeno na 115 nadjenih ciljeva
# (runs/nodule_bm/sazetak_v5.json). Prethodna verzija bez B/M: clinical_predict_png_bez_bm.py
MAL_MODEL = HERE / "runs" / "malig2d" / "png_v4_best.pth"
MAL_EVAL = HERE / "runs" / "nodule_bm" / "png_test_v4.json"
MAL_SAZETAK = HERE / "runs" / "nodule_bm" / "sazetak_v5.json"
MAL_UPOZORENJE = ("Procjena malignosti uglavnom prati velicinu nodula; AUC {auc:.2f} na pronadjenim nodulima (LIDC test, "
                  "{n} nodula); ocjena radiologa, ne patohistologija.")
_M = {}


def load_models(dev):
    if _M.get("dev") == str(dev):
        return _M
    det, ck = PR.load_det(dev)                                  # isti detektor kao png_recall (runs/png_det)
    fck = torch.load(FPR, map_location="cpu", weights_only=False)
    fm = T.build_fpr(); fm.load_state_dict(fck["model"]); fm.to(dev).eval()
    ev = json.loads(EVAL.read_text())
    cfg = json.loads((SYS / "ceiling_val.json").read_text())["cfg"]
    import malig_2d as M2
    mm = M2.build(); mm.load_state_dict(torch.load(MAL_MODEL, map_location="cpu", weights_only=False)["model"]); mm.to(dev).eval()
    sz = json.loads(MAL_SAZETAK.read_text())["png"]["standardna"]
    _M.update(dev=str(dev), det=det, fpr=fm, thr=ev["thr(val)"], cfg=cfg, ev=ev, det_epoch=ck["epoch"], fpr_epoch=fck["epoch"],
              mal=mm, mal_thr=json.loads(MAL_EVAL.read_text())["thr_mal(val)"]["youden"],
              mal_auc=sz["point"]["auc_det"], mal_n=sz["nadjenih_nodula_sa_oznakom"])
    return _M


@torch.no_grad()
def candidates(img, dev):
    """img: 512x512 0..1 -> lista (logit_detektora, y, x, px) i logiti faze 2 (isti redoslijed)."""
    M = load_models(dev)
    mm = PR.maps_for(M["det"], [img], dev, M["cfg"]["flip"])[0]
    cs = PR.gen(mm, M["cfg"])
    f2 = T.fpr_scores(M["fpr"], [img], [cs], dev)[0]
    return cs, f2


def analyze(arr, mode, dev):
    """arr: ucitana slika (cv2.IMREAD_UNCHANGED). Vraca izvjestaj, sliku sa nalazima (BGR), upozorenja."""
    M = load_models(dev)
    img, f = T.image_from_upload(arr)
    warn = []
    if abs(f - 1) > 1e-3:
        warn.append(f"Slika nije 512 px: skalirana faktorom {f:.3f}. Na testu su presjeci bili 512 × 512.")
    if np.asarray(arr).ndim == 3:
        warn.append("Slika je u boji i pretvorena je u sivu.")
    cs, f2 = candidates(img, dev)
    thr = M["thr"][MODES[mode]]
    rows = []
    for (sd, y, x, px), s2 in sorted(zip(cs, f2), key=lambda t: -t[1]):
        if s2 > thr:
            rows.append({"red": round(y / f, 1), "kolona": round(x / f, 1), "logit_faze2": round(float(s2), 3),
                         "vjerovatnoca": round(float(1 / (1 + np.exp(-s2))), 3), "piksela_detektora": int(px)})
    import malig_2d as M2
    for i, r in enumerate(rows, 1):
        r["id"] = i
        y, x = int(round(r["red"] * f)), int(round(r["kolona"] * f))      # isto kao evaluacija: round(y), round(x) na 512 slici
        ml = M2.logit_of(M["mal"], [M2.crop_box_img(img[None], M2.fixed_box(y, x))], dev)
        r.update({"malignost_logit": round(ml, 4), "skor_malignosti": round(float(1 / (1 + np.exp(-ml))), 3),
                  "sumnjivo_maligno(youden)": bool(ml >= M["mal_thr"])})
    vis = cv2.cvtColor(np.round(img * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for r in rows:
        y, x = int(round(r["red"] * f)), int(round(r["kolona"] * f))
        cv2.circle(vis, (x, y), 14, (252, 151, 177), 2)                    # lesion-nodule #b197fc (BGR)
        cv2.putText(vis, f"#{r['id']}", (x + 16, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (252, 151, 177), 1, cv2.LINE_AA)
    op = M["ev"]["varijante"]["std"]["radne_tacke(thr val)"][MODES[mode]]
    rep = {"sistem": "PNG2: 2D detektor + zrcaljenje + faza 2 (odjeljak 7.8.6)", "rezim": mode,
           "kandidata_detektora": len(cs), "nodule": rows, "prag_faze2": round(float(thr), 3),
           "sirina": int(np.asarray(arr).shape[1]), "visina": int(np.asarray(arr).shape[0]),
           "na_LIDC_testu": {"osjetljivost": round(op["sens"], 3), "osjetljivost_ci95": [round(v, 3) for v in op["sens_ci95"]],
                             "lazni_po_presjeku": round(op["fp_po_presjeku"], 2),
                             "cpm_po_presjeku": round(M["ev"]["varijante"]["std"]["froc_po_presjeku"]["cpm"], 3)},
           "skaliranje": round(f, 4), "ogranicenja": LIMITS,
           "malignost": {"model": "PNG v4 (isjecak 162 px)", "prag_youden(val)": M["mal_thr"], "auc_na_nadjenim_nodulima(test)": M["mal_auc"],
                         "n_test": M["mal_n"], "upozorenje": MAL_UPOZORENJE.format(auc=M["mal_auc"], n=M["mal_n"])}}
    return rep, vis, warn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("--mode", default="standardna", choices=list(MODES))
    ap.add_argument("--out", default="izvjestaj_png"); ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    arr = cv2.imread(a.image, cv2.IMREAD_UNCHANGED)
    if arr is None:
        sys.exit(f"slika se ne moze procitati: {a.image}")
    rep, vis, warn = analyze(arr, a.mode, torch.device(a.device))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "nalazi.png"), vis)
    (out / "izvjestaj.json").write_text(json.dumps({**rep, "upozorenja": warn}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({**rep, "upozorenja": warn}, ensure_ascii=False, indent=1))
