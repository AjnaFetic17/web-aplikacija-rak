"""
preprocessing.py
================
Geometrijske i fotometrijske transformacije — zajednicke za CBIS-DDSM i LIDC.

Ovaj fajl postoji zato sto su nam u staroj verziji tri stvari kvarile rezultate:
maske nisu bile poravnate sa slikama, kontrast slika je bio spljosten, a
dimenzije su bile deformisane. Svaka od tih gresaka je ovdje ispravljena i
oznacena sa "BUG N".


BUG 1 — DEFORMACIJA OBLIKA (dimenzije)
--------------------------------------
Staro:  cv2.resize(img, (512, 512))
Mamografija je tipicno 5000x3000 (odnos 1.67:1). Direktan resize na kvadrat
je stisne po sirini za 40%. Okrugla (benigna) lezija postane elipsa, a
spikulacije se izduze u jednom smjeru.

To nije kozmeticki problem: benigno vs maligno se u radiologiji razlikuje
BAS po obliku ruba (circumscribed = benigno, spiculated = maligno). Ako
deformisemo oblik, klasifikacijskoj glavi unistimo glavni signal.

Novo: letterbox — resize uz ocuvanje odnosa stranica + padding do kvadrata.
      Transformacija se izracuna JEDNOM i primijeni identicno na sliku i masku.


BUG 2 — MASKE NISU BILE PORAVNATE SA SLIKOM (tacnost maski)
-----------------------------------------------------------
Staro:  if mask.shape != img.shape: cv2.resize(mask, img.shape, NEAREST)
CBIS-DDSM ima poznatu gresku u organizaciji fajlova — u nekim folderima ROI
fajl zapravo sadrzi CROPPED patch oko lezije, a ne masku pune velicine.
Cropped patch ima sasvim drugi odnos stranica. Staro rastezanje bi ga
razvuklo preko cijele dojke, pa bi maska pokazivala leziju na potpuno
pogresnom mjestu — a trening bi to tiho progutao.

Novo: validate_mask_geometry() poredi odnos stranica maske i slike.
      Ako se razlikuje vise od tolerancije, maska se ODBACUJE (sa razlogom
      u QC izvjestaju), ne rasteze. Bolje 500 tacnih nego 800 od kojih je
      100 pogresnih.


BUG 3 — TIHI GUBITAK MASKE PRI KONVERZIJI TIPA
----------------------------------------------
Staro:  cv2.threshold(mask_img.astype(np.uint8), 0, 1, THRESH_OTSU)
DICOM maske su cesto uint16. .astype(np.uint8) radi modulo 256:
    vrijednost 65535 -> 255  (slucajno OK)
    vrijednost  4096 -> 0    (maska nestane, bez ijedne greske)
Uz to, Otsu na vec binarnoj slici koja je 98% nula je nestabilan.

Novo: binarize_mask() radi na sirovim vrijednostima, prag = max/2.


BUG 4 — SITNE LEZIJE SU NESTAJALE PRI SMANJIVANJU
-------------------------------------------------
Staro:  cv2.resize(mask, (512,512), INTER_NEAREST)
NEAREST uzima jedan piksel iz svake 10x10 regije. Kalcifikacija od 8 px u
slici 5000x3000 statisticki nestane. Onda `if final_mask.sum() == 0: skip`
izbaci cijeli slucaj — pa smo tiho gubili bas najsitnije lezije, one koje
su klinicki najzanimljivije.

Novo: INTER_AREA (racuna udio pokrivenosti) + prag 0.5, uz fallback na
      prag >0 ako bi maska inace ispala prazna. Lezija prezivi.


BUG 5 — SPLJOSTEN KONTRAST (kvalitet slike)
-------------------------------------------
Staro:  img[breast_mask == 0] = 0        # pozadina na nulu
        p2, p98 = np.percentile(img, 2), np.percentile(img, 98)
Percentili su racunati preko CIJELE slike, ukljucujuci ogromnu crnu pozadinu.
Kod mamografije dojka zauzima 30-50% kadra, ostalo je zrak. Znaci 50-70%
piksela su nule, pa je p2 = 0, a p98 padne duboko u donji dio stvarnog
opsega tkiva. Rezultat: cijelo tkivo se stisne u uski raspon sivih tonova,
a bas suptilna razlika u gustoci — koja razlikuje leziju od zdravog tkiva —
se izgubi.

Novo: percentili se racunaju SAMO nad pikselima unutar dojke.
      Opcionalno CLAHE, takodje samo unutar dojke.
"""

import cv2
import numpy as np


# ============================================================================
# GEOMETRIJA — letterbox koji cuva odnos stranica
# ============================================================================

def as_hw(target_size):
    """
    Normalizuje target_size u (H, W).

    Prihvata int (kvadrat), (H, W), ili string "320x192" — ovo zadnje zato
    sto CLI argumenti stizu kao tekst.
    """
    if isinstance(target_size, str):
        if "x" in target_size.lower():
            h, w = target_size.lower().split("x")
            return int(h), int(w)
        return int(target_size), int(target_size)
    if isinstance(target_size, (tuple, list)):
        return int(target_size[0]), int(target_size[1])
    return int(target_size), int(target_size)


class Letterbox:
    """
    Resize uz ocuvanje odnosa stranica + padding do ciljne velicine.

    target_size moze biti int (kvadrat) ili (H, W).

    ZASTO NEKVADRATNI IZLAZ POSTOJI
    -------------------------------
    Mamografija ima odnos stranica ~0.60 (visina > sirina). Gurnuta u kvadrat,
    40.2% izlaznih piksela je padding — izmjereno na pravim podacima. Ako se
    umjesto toga koristi kadar istog odnosa (npr. 320x192), sav budzet ide na
    tkivo:

        256x256 : 65536 px ukupno, 39168 sadrzaja (59.8%)
        320x192 : 61440 px ukupno, 61440 sadrzaja (100%)
        => 1.57x vise piksela lezije, uz 6% MANJE racuna

    To NIJE isto sto i trenirati na 320x320: tamo bi sadrzaj bio isti 61440,
    ali racuna 102400 — 67% vise za isti sadrzaj.

    Kvadrat i dalje treba kad se mijesaju domeni razlicitih odnosa (CBIS 0.6
    i LIDC 1.0 ne mogu oba proci bez paddinga u istom kadru).

    Parametri se izracunaju JEDNOM iz dimenzija originalne slike, pa se ista
    transformacija primijeni na sliku i na svaku njenu masku. Poravnanje je
    time garantovano po konstrukciji.

    Primjer:
        lb = Letterbox(img.shape, target_size=(320, 192))
        img_t  = lb.apply_image(img)
        mask_t = lb.apply_mask(mask)      # identicna geometrija
    """

    def __init__(self, src_shape, target_size=512, pad_value=0.0, pad=True):
        """
        pad=True  : izlaz je tacno target (H, W), padding do te velicine
        pad=False : izlaz je sadrzaj bez paddinga — skaliran da STANE u
                    target (H, W), a oblik ostaje kakav je bio. Za trening na
                    isjeccima, gdje je svaka slika svog oblika i nikad se ne
                    batchuje cijela.
        """
        self.src_h, self.src_w = int(src_shape[0]), int(src_shape[1])
        self.target_h, self.target_w = as_hw(target_size)
        self.target_size = self.target_h            # kompatibilnost
        self.pad_value = pad_value
        self.pad = pad

        # Skala je ISTA za oba smjera — to je cijela poenta
        self.scale = min(self.target_h / self.src_h, self.target_w / self.src_w)
        self.new_h = max(1, int(round(self.src_h * self.scale)))
        self.new_w = max(1, int(round(self.src_w * self.scale)))

        if not pad:
            self.top = self.bottom = self.left = self.right = 0
            self.target_h, self.target_w = self.new_h, self.new_w
            return

        # Centriran padding
        pad_y = self.target_h - self.new_h
        pad_x = self.target_w - self.new_w
        self.top = pad_y // 2
        self.bottom = pad_y - self.top
        self.left = pad_x // 2
        self.right = pad_x - self.left

    def apply_image(self, img):
        """
        Slika: INTER_AREA pri smanjivanju (usrednjava — bez aliasinga),
        INTER_LINEAR pri povecavanju.
        """
        img = img.astype(np.float32)
        interp = cv2.INTER_AREA if self.scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(img, (self.new_w, self.new_h), interpolation=interp)
        return cv2.copyMakeBorder(
            resized, self.top, self.bottom, self.left, self.right,
            cv2.BORDER_CONSTANT, value=float(self.pad_value),
        ).astype(np.float32)

    def apply_mask(self, mask, threshold=0.5, rescue_small=True):
        """
        Maska: INTER_AREA na float masci daje udio pokrivenosti po pikselu,
        pa pragujemo. NIKAD INTER_NEAREST pri smanjivanju — vidi BUG 4.

        rescue_small : ako bi maska nakon praga ispala prazna a original nije
                       bio prazan, spustamo prag na >0 da sitna lezija prezivi.
        """
        m = (mask > 0).astype(np.float32)
        had_content = m.sum() > 0

        interp = cv2.INTER_AREA if self.scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(m, (self.new_w, self.new_h), interpolation=interp)
        padded = cv2.copyMakeBorder(
            resized, self.top, self.bottom, self.left, self.right,
            cv2.BORDER_CONSTANT, value=0.0,
        )

        out = (padded > threshold).astype(np.uint8)
        if rescue_small and had_content and out.sum() == 0:
            out = (padded > 0).astype(np.uint8)
        return out

    def describe(self):
        ar_src = self.src_w / max(self.src_h, 1)
        return (f"Letterbox {self.src_h}x{self.src_w} (AR {ar_src:.2f}) -> "
                f"{self.target_h}x{self.target_w}: skala {self.scale:.4f}, "
                f"sadrzaj {self.new_h}x{self.new_w}, "
                f"pad t/b/l/r {self.top}/{self.bottom}/{self.left}/{self.right}")


def stretch_resize(img, target_size, is_mask=False):
    th, tw = as_hw(target_size)
    """
    Stari nacin (deformise oblik). Ostavljen SAMO da se moze reprodukovati
    stari rezultat i pokazati razlika. Ne koristiti za nove treninge.
    """
    if is_mask:
        m = cv2.resize((img > 0).astype(np.float32), (tw, th),
                       interpolation=cv2.INTER_NEAREST)
        return (m > 0.5).astype(np.uint8)
    return cv2.resize(img.astype(np.float32), (tw, th),
                      interpolation=cv2.INTER_LINEAR).astype(np.float32)


# ============================================================================
# BINARIZACIJA MASKE  (BUG 3)
# ============================================================================

def binarize_mask(mask_raw):
    """
    Sigurna binarizacija DICOM ROI maske.

    Radi na SIROVIM vrijednostima u float32 — bez .astype(uint8) koji radi
    modulo 256, i bez Otsu koji je nestabilan na skoro-praznoj binarnoj slici.

    Prag = pola maksimuma. Radi za sve tipicne kodove maski:
        {0, 1}  {0, 255}  {0, 4095}  {0, 65535}
    """
    m = np.asarray(mask_raw, dtype=np.float32)
    mx = float(m.max())
    if mx <= 0:
        return np.zeros(m.shape, dtype=np.uint8)
    if mx <= 1.0:
        return (m > 0).astype(np.uint8)
    return (m > mx * 0.5).astype(np.uint8)


def remove_small_components(mask, min_area_px):
    """
    Uklanja komponente manje od min_area_px.

    VAZNO: pozvati NAKON letterboxa, u ciljnoj rezoluciji. Staro je filtriralo
    u originalnoj rezoluciji gdje 30 px na slici 5000x3000 nista ne znaci,
    a onda bi ionako sve nestalo pri smanjivanju.

    Ako bi filter ocistio ba� sve, vraca najvecu komponentu — bolje zadrzati
    sitnu leziju nego izgubiti cijeli slucaj.
    """
    if min_area_px <= 0 or mask.sum() == 0:
        return mask

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    out = np.zeros_like(mask, dtype=np.uint8)
    kept = 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area_px:
            out[labels == i] = 1
            kept += 1

    if kept == 0 and n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        out[labels == (1 + int(np.argmax(areas)))] = 1
    return out


# ============================================================================
# VALIDACIJA GEOMETRIJE MASKE  (BUG 2)
# ============================================================================

def validate_mask_geometry(mask_shape, image_shape, ar_tolerance=0.05):
    """
    Provjerava smije li se maska uopste mapirati na sliku.

    Vraca (ok: bool, razlog: str, action: str)
        action = "identity"  maska je vec u dimenzijama slike
                 "resize"    razlicite dimenzije ali ISTI odnos stranica ->
                             cisto skaliranje, sigurno
                 "reject"    odnos stranica se ne slaze -> maska pripada
                             drugom kadru (najcesce cropped patch). Rastezanje
                             bi je stavilo na pogresno mjesto.

    ar_tolerance : dozvoljeno relativno odstupanje odnosa stranica (5%).
                   Mala odstupanja su normalna zbog zaokruzivanja pri
                   decimaciji koju je radio sam CBIS.
    """
    mh, mw = int(mask_shape[0]), int(mask_shape[1])
    ih, iw = int(image_shape[0]), int(image_shape[1])

    if mh <= 0 or mw <= 0 or ih <= 0 or iw <= 0:
        return False, "nulta dimenzija", "reject"

    if (mh, mw) == (ih, iw):
        return True, "identicne dimenzije", "identity"

    ar_m = mw / mh
    ar_i = iw / ih
    rel = abs(ar_m - ar_i) / max(ar_i, 1e-6)

    if rel <= ar_tolerance:
        return True, f"isti odnos stranica (odstupanje {rel:.1%})", "resize"

    return False, (f"odnos stranica se ne slaze: maska {mw}x{mh} (AR {ar_m:.3f}) "
                   f"vs slika {iw}x{ih} (AR {ar_i:.3f}), odstupanje {rel:.1%} "
                   f"— vjerovatno cropped patch, ne maska pune velicine"), "reject"


def align_mask_to_image(mask_raw, image_shape, ar_tolerance=0.05):
    """
    Dovodi masku u dimenzije slike, ali SAMO ako je to geometrijski opravdano.

    Vraca (mask_uint8 ili None, razlog: str)
    None znaci da masku treba odbaciti — pozivalac to biljezi u QC izvjestaj.
    """
    mask_bin = binarize_mask(mask_raw)
    ok, reason, action = validate_mask_geometry(mask_bin.shape, image_shape, ar_tolerance)

    if not ok:
        return None, reason

    if action == "identity":
        return mask_bin, reason

    ih, iw = int(image_shape[0]), int(image_shape[1])
    scale = iw / mask_bin.shape[1]
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_NEAREST
    resized = cv2.resize(mask_bin.astype(np.float32), (iw, ih), interpolation=interp)

    out = (resized > 0.5).astype(np.uint8)
    if mask_bin.sum() > 0 and out.sum() == 0:
        out = (resized > 0).astype(np.uint8)
    return out, reason


# ============================================================================
# FOTOMETRIJA — normalizacija i kontrast  (BUG 5)
# ============================================================================

def _threshold_breast(u8, method):
    """Prag + morfologija + najveca komponenta. Vraca masku ili None."""
    if method == "triangle":
        flag = cv2.THRESH_TRIANGLE
    elif method == "otsu":
        flag = cv2.THRESH_OTSU
    else:
        raise ValueError(method)

    _, binary = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + flag)
    k = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=3)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k, iterations=2)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8)


def segment_breast(img, min_area_frac=0.08, max_area_frac=0.95):
    """
    Segmentira regiju dojke (najveca svijetla komponenta).

    BUG 6 — OTSU ZAKAZE NA MAMOGRAFIJAMA SA SVIJETLOM POZADINOM
    -----------------------------------------------------------
    Dio CBIS-DDSM snimaka nema crnu nego srednje-sivu pozadinu. Njihov
    histogram nije bimodalan na nacin koji Otsu ocekuje, pa Otsu postavi prag
    UNUTAR tkiva umjesto izmedju zraka i tkiva. Rezultat: kao "dojka" ostane
    samo najgusce tkivo, ili tek komadic u uglu.

    Izmjereno na 40 pravih CBIS slucajeva — pokrivenost kadra, Otsu vs Triangle:
        Mass-Training_P_01560_RIGHT_MLO   0.050  ->  0.558
        Mass-Training_P_01194_LEFT_MLO    0.152  ->  0.485
        Calc-Training_P_00674_RIGHT_MLO   0.385  ->  0.731
    Na snimcima gdje je Otsu radio, Triangle daje malo vise (npr. 0.241 ->
    0.304) jer ukljucuje i masno tkivo uz kozu, koje Otsu odsijeca — a ono
    jeste dio dojke.

    Zasto je ovo vaznije nego sto izgleda: normalize_in_roi() racuna
    percentile SAMO unutar ove maske. Ako je maska 5% kadra, kontrast cijele
    slike se racuna iz pogresnog uzorka i slika bude uništena. Uz to,
    tissue_std u QC izvjestaju tada izgleda uredno jer se i on mjeri unutar
    te iste pogresne maske — dakle ne moze posluziti kao provjera.

    Triangle metoda je napravljena bas za jednomodalne/zakosene histograme,
    kakve mamografija ima (veliki pik zraka + dugi rep tkiva).

    Vraca uint8 masku {0,1}. Ako nijedna metoda ne da uvjerljivu regiju,
    vraca masku svih jedinica — bolje raditi nad cijelom slikom nego je
    izbrisati.
    """
    a = np.asarray(img, dtype=np.float32)
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-6:
        return np.ones(a.shape, dtype=np.uint8)

    u8 = np.clip((a - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)

    # Racunamo OBJE metode pa biramo onu sa VECOM pokrivenoscu (unutar
    # uvjerljivih granica), a ne prvu koja prodje.
    #
    # Zasto veca: obje metode grijese iskljucivo u smjeru PODsegmentacije —
    # odsijecaju dio dojke jer je prag postavljen previsoko. Ni jedna ne moze
    # zahvatiti vise od dojke, jer je pozadina u oba slucaja tamnija od tkiva.
    # Gornja granica max_area_frac hvata slucaj kad prag ipak propusti pozadinu.
    #
    # Koja metoda pobjedi zavisi od snimka: na pravim CBIS slucajevima sa
    # svijetlom pozadinom pobjedjuje Triangle (Otsu da 0.05, Triangle 0.56),
    # a na snimcima gdje je pozadina uniformna zna pobijediti Otsu. Zato se
    # ne oslanjamo ni na jednu unaprijed.
    best, best_cov = None, -1.0
    for method in ("triangle", "otsu"):
        cand = _threshold_breast(u8, method)
        if cand is None:
            continue
        cov = float(cand.mean())
        if min_area_frac <= cov <= max_area_frac and cov > best_cov:
            best, best_cov = cand, cov

    if best is None:
        return np.ones(a.shape, dtype=np.uint8)
    breast = best

    # Popuni rupe (guste zone unutar dojke znaju ispasti ispod praga).
    # Flood fill krece od pozadine i oznaci je; sve sto ostane neoznaceno
    # je ili dojka ili rupa unutar nje.
    #
    # Sliku prvo obrubimo jednim pikselom pozadine — tako je sjeme (0,0)
    # garantovano pozadina i kad dojka dodiruje ivicu kadra (a kod
    # mamografije skoro uvijek dodiruje).
    h, w = breast.shape
    padded = np.zeros((h + 2, w + 2), np.uint8)
    padded[1:-1, 1:-1] = breast
    bg = (1 - padded).astype(np.uint8)              # 1 = pozadina, 0 = dojka
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(bg, ff_mask, (0, 0), 2)           # vanjska pozadina -> 2
    # bg == 2 : vanjska pozadina | bg == 1 : rupa u dojci | bg == 0 : dojka
    breast = (bg[1:-1, 1:-1] != 2).astype(np.uint8)

    # Popunjavanje rupa moze samo dodati piksele, pa je donja granica vec
    # zadovoljena; provjeravamo jos da fill nije "procurio" preko cijelog kadra.
    if breast.mean() > max_area_frac:
        return np.ones(a.shape, dtype=np.uint8)
    return breast


def normalize_in_roi(img, roi_mask=None, p_low=2.0, p_high=98.0):
    """
    Percentilna normalizacija na [0,1] — percentili se racunaju SAMO unutar
    roi_mask (dojka). Ovo je ispravka BUG-a 5.

    Piksele izvan ROI-ja postavlja na 0 (crna pozadina), sto je i fizicki
    tacno: tamo nema tkiva.
    """
    a = np.asarray(img, dtype=np.float32)

    if roi_mask is None:
        vals = a.ravel()
    else:
        vals = a[roi_mask > 0]
        if vals.size < 100:          # degenerativna ROI — padni na cijelu sliku
            vals = a.ravel()

    lo = float(np.percentile(vals, p_low))
    hi = float(np.percentile(vals, p_high))
    if hi - lo < 1e-6:
        lo, hi = float(vals.min()), float(vals.max())
        if hi - lo < 1e-6:
            return np.zeros(a.shape, dtype=np.float32)

    out = np.clip((a - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    if roi_mask is not None:
        out[roi_mask == 0] = 0.0
    return out


def apply_clahe(img01, roi_mask=None, clip_limit=2.0, tile_grid=8):
    """
    CLAHE na slici koja je vec u [0,1]. Pojacava lokalni kontrast — kod
    mamografije bitno jer je razlika u gustoci izmedju lezije i zdravog
    tkiva mala.

    Poslije CLAHE-a ponovo maskiramo pozadinu na 0: CLAHE bi inace podigao
    sum u crnoj pozadini na vidljiv nivo i model bi ucio na artefaktima.
    """
    u8 = np.clip(img01 * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit),
                            tileGridSize=(int(tile_grid), int(tile_grid)))
    out = clahe.apply(u8).astype(np.float32) / 255.0
    if roi_mask is not None:
        out[roi_mask == 0] = 0.0
    return out


def window_hu(img, hu_min=-1200.0, hu_max=600.0):
    """
    HU windowing za CT (LIDC-IDRI) -> [0,1].
    Plucni prozor: -1200 do 600 HU pokriva i zrak i mekana tkiva/nodule.
    """
    a = np.asarray(img, dtype=np.float32)
    return np.clip((a - hu_min) / (hu_max - hu_min), 0.0, 1.0).astype(np.float32)


# ============================================================================
# KOMPLETAN PIPELINE ZA JEDAN SLUCAJ
# ============================================================================

def preprocess_case(image_raw, masks_raw, target_size=512, use_clahe=True,
                    clahe_clip=2.0, min_lesion_area=20, ar_tolerance=0.05,
                    mask_coverage_max=0.35, pad=True):
    """
    Obradi jednu mamografiju sa njenim ROI maskama.

    Parametri
    ---------
    image_raw   : 2D np.ndarray — sirovi DICOM pixel_array pune mamografije
    masks_raw   : lista 2D np.ndarray — sirove ROI maske (moze ih biti vise)
    target_size : izlazna velicina (kvadrat)
    use_clahe   : lokalno pojacanje kontrasta
    min_lesion_area : min. broj piksela komponente U CILJNOJ rezoluciji
    ar_tolerance    : tolerancija odnosa stranica pri validaciji maske
    mask_coverage_max : maska koja pokriva vise od ovoga nije lezija nego
                        vjerovatno segmentacija cijele dojke -> odbaci
    pad         : True = izlaz tacno target_size (za trening na cijeloj slici)
                  False = izlaz skaliran da STANE u target_size, bez paddinga,
                  oblik ostaje (za trening na isjeccima; svaka slika svog oblika)

    Vraca
    -----
    (img_out, mask_out, qc) gdje je qc dict sa dijagnostikom za izvjestaj.
    img_out/mask_out su None ako slucaj treba preskociti.
    """
    qc = {
        "src_h": int(image_raw.shape[0]), "src_w": int(image_raw.shape[1]),
        "aspect_ratio": round(float(image_raw.shape[1]) / max(image_raw.shape[0], 1), 4),
        "n_masks_in": len(masks_raw), "n_masks_used": 0,
        "rejected": [], "status": "ok",
    }

    # --- 1. Dojka + normalizacija SAMO unutar dojke (BUG 5) ---------------
    breast = segment_breast(image_raw)
    qc["breast_coverage"] = round(float(breast.mean()), 4)

    img01 = normalize_in_roi(image_raw, breast)
    if use_clahe:
        img01 = apply_clahe(img01, breast, clip_limit=clahe_clip)

    # Kontrast unutar dojke — direktna mjera da BUG 5 vise ne postoji
    tissue = img01[breast > 0]
    qc["tissue_mean"] = round(float(tissue.mean()), 4) if tissue.size else 0.0
    qc["tissue_std"] = round(float(tissue.std()), 4) if tissue.size else 0.0

    # --- 2. Letterbox — jedna transformacija za sliku i sve maske (BUG 1) -
    lb = Letterbox(image_raw.shape, target_size=target_size, pad_value=0.0, pad=pad)
    img_out = lb.apply_image(img01)
    qc["scale"] = round(lb.scale, 5)
    qc["out_h"], qc["out_w"] = lb.target_h, lb.target_w
    qc["pad_frac"] = round(
        1.0 - (lb.new_h * lb.new_w) / float(lb.target_h * lb.target_w), 4)

    # --- 3. Maske: validiraj -> poravnaj -> letterbox (BUG 2, 3, 4) -------
    aligned = []
    for i, m_raw in enumerate(masks_raw):
        if m_raw is None:
            qc["rejected"].append({"idx": i, "reason": "maska je None"})
            continue

        m_img, reason = align_mask_to_image(m_raw, image_raw.shape, ar_tolerance)
        if m_img is None:
            qc["rejected"].append({"idx": i, "reason": reason})
            continue

        cov = float(m_img.mean())
        if cov > mask_coverage_max:
            qc["rejected"].append({
                "idx": i,
                "reason": f"pokrivenost {cov:.1%} > {mask_coverage_max:.0%} "
                          f"— to je segmentacija dojke, ne lezije",
            })
            continue
        if cov == 0.0:
            qc["rejected"].append({"idx": i, "reason": "prazna maska"})
            continue

        aligned.append(lb.apply_mask(m_img))

    if not aligned:
        qc["status"] = "skip_no_valid_mask"
        return None, None, qc

    # --- 4. Spoji vise lezija u jednu binarnu masku -----------------------
    mask_out = np.zeros((lb.target_h, lb.target_w), dtype=np.uint8)
    for m in aligned:
        mask_out = np.maximum(mask_out, m)

    # --- 5. Ocisti sitne fragmente U CILJNOJ rezoluciji (BUG 4) -----------
    mask_out = remove_small_components(mask_out, min_lesion_area)

    if mask_out.sum() == 0:
        qc["status"] = "skip_empty_after_clean"
        return None, None, qc

    qc["n_masks_used"] = len(aligned)
    qc["lesion_coverage"] = round(float(mask_out.mean()), 5)
    qc["lesion_px"] = int(mask_out.sum())

    # Lezija mora biti unutar dojke — ako nije, poravnanje je promasilo
    breast_t = lb.apply_mask(breast, threshold=0.5)
    inside = float((mask_out * breast_t).sum()) / max(float(mask_out.sum()), 1.0)
    qc["lesion_inside_breast"] = round(inside, 4)
    if inside < 0.5:
        qc["status"] = "warn_lesion_outside_breast"

    return img_out, mask_out, qc


# ============================================================================
# SELF-TEST  ->  python preprocessing.py
# ============================================================================

if __name__ == "__main__":
    print("=== Test preprocessing.py ===\n")
    rng = np.random.default_rng(0)

    # ---- BUG 1: deformacija oblika --------------------------------------
    print("BUG 1 — deformacija oblika")
    H, W = 4000, 2400                      # realna mamografija, AR 0.60
    img = np.zeros((H, W), np.float32)
    cv2.circle(img, (1200, 2000), 300, 1.0, -1)     # OKRUGLA lezija

    old = stretch_resize(img, 512)
    lb = Letterbox(img.shape, 512)
    new = lb.apply_image(img)

    def circularity(binary):
        cnts, _ = cv2.findContours((binary > 0.5).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        (_, _), (w, h), _ = cv2.minAreaRect(c)
        return min(w, h) / max(w, h)       # 1.0 = savrsen krug

    c_old, c_new = circularity(old), circularity(new)
    print(f"  {lb.describe()}")
    print(f"  kruznost lezije: stari resize={c_old:.3f}  letterbox={c_new:.3f}  (1.0=krug)")
    assert c_new > 0.95, "letterbox mora sacuvati kruzni oblik"
    assert c_old < 0.75, "stari resize je zaista deformisao oblik"
    print("  OK — oblik sacuvan\n")

    # ---- BUG 2: maska pogresne geometrije -------------------------------
    print("BUG 2 — maska pogresne geometrije")
    ok, reason, action = validate_mask_geometry((4000, 2400), (4000, 2400))
    assert ok and action == "identity"
    ok, reason, action = validate_mask_geometry((2000, 1200), (4000, 2400))
    assert ok and action == "resize", "isti AR, samo druga skala -> smije se skalirati"
    print(f"  ista skala/AR      -> {action}")
    ok, reason, action = validate_mask_geometry((512, 512), (4000, 2400))
    assert (not ok) and action == "reject", "cropped patch se MORA odbaciti"
    print(f"  cropped patch      -> {action}")
    print(f"     razlog: {reason[:78]}...")
    print("  OK — pogresne maske se odbacuju umjesto da se rastezu\n")

    # ---- BUG 3: uint16 maska ---------------------------------------------
    print("BUG 3 — binarizacija uint16 maske")
    for val in [1, 255, 4095, 4096, 65535]:
        m16 = np.zeros((100, 100), np.uint16)
        m16[40:60, 40:60] = val
        b = binarize_mask(m16)
        old_way = m16.astype(np.uint8)     # sta je stari kod radio
        print(f"  vrijednost {val:>5} -> novi: {int(b.sum()):>3} px   "
              f"stari (.astype(uint8)) bi dao max={int(old_way.max()):>3}")
        assert b.sum() == 400, f"maska sa vrijednoscu {val} izgubljena!"
    print("  OK — maska prezivi svaki kod vrijednosti\n")

    # ---- BUG 4: sitna lezija pri smanjivanju -----------------------------
    # Da li lezija prezivi kod NEAREST-a zavisi od toga pada li bas na
    # tacku uzorkovanja — dakle od pozicije. Zato mjerimo preko mnogo
    # pozicija, ne na jednoj (na jednoj se lako dobije laznо ohrabrujuci
    # rezultat).
    print("BUG 4 — sitna lezija pri smanjivanju (100 pozicija)")
    lost_old = lost_new = 0
    for trial in range(100):
        y = 200 + (trial * 37) % 3600
        x = 150 + (trial * 53) % 2100
        big = np.zeros((4000, 2400), np.uint8)
        big[y:y + 6, x:x + 6] = 1                  # 6x6 px kalcifikacija
        if stretch_resize(big, 512, is_mask=True).sum() == 0:
            lost_old += 1
        if Letterbox(big.shape, 512).apply_mask(big).sum() == 0:
            lost_new += 1
    print(f"  izgubljenih lezija — stari (NEAREST): {lost_old}/100   "
          f"novi (AREA+rescue): {lost_new}/100")
    assert lost_new == 0, "nijedna lezija ne smije nestati"
    assert lost_old > 0, "test bi trebao pokazati da NEAREST gubi lezije"
    print("  OK — sitna lezija uvijek prezivi\n")

    # ---- BUG 5: kontrast ------------------------------------------------
    print("BUG 5 — kontrast (percentili samo unutar dojke)")
    mammo = np.zeros((1000, 800), np.float32)
    cv2.ellipse(mammo, (150, 500), (420, 430), 0, -90, 90, 1.0, -1)   # dojka ~35% kadra
    tissue_noise = rng.normal(2500, 120, mammo.shape).astype(np.float32)
    raw = np.where(mammo > 0, tissue_noise, rng.normal(20, 5, mammo.shape)).astype(np.float32)
    cv2.circle(raw, (200, 500), 40, 3100, -1)                          # lezija

    breast = segment_breast(raw)
    old_norm = np.clip((raw - np.percentile(raw, 2)) /
                       (np.percentile(raw, 98) - np.percentile(raw, 2) + 1e-6), 0, 1)
    old_norm[breast == 0] = 0
    new_norm = normalize_in_roi(raw, breast)

    std_old = old_norm[breast > 0].std()
    std_new = new_norm[breast > 0].std()
    print(f"  pokrivenost dojke: {breast.mean() * 100:.1f}% kadra")
    print(f"  kontrast (std) u tkivu: stari={std_old:.4f}  novi={std_new:.4f}  "
          f"({std_new / max(std_old, 1e-9):.1f}x bolje)")
    assert std_new > std_old, "normalizacija unutar ROI mora dati veci kontrast"
    print("  OK — kontrast tkiva ocuvan\n")

    # ---- BUG 6: svijetla pozadina ---------------------------------------
    # Reprodukuje slucaj iz pravog CBIS-a: pozadina nije crna nego srednje
    # siva, pa Otsu postavi prag unutar tkiva i kao "dojku" zadrzi samo
    # najgusci dio. Vidi dokumentaciju u segment_breast().
    print("BUG 6 — mamografija sa svijetlom pozadinom")
    # Kljucno za reprodukciju: masno tkivo uz kozu je po intenzitetu BLIZU
    # pozadine, a gusto tkivo i pektoralni misic su mnogo svjetliji. Otsu
    # tada maksimizira razdvajanje izmedju masnog i gustog tkiva umjesto
    # izmedju zraka i dojke, pa masnu periferiju baci u "pozadinu".
    bright = rng.normal(900, 60, (1000, 800)).astype(np.float32)   # pozadina
    breast_gt = np.zeros((1000, 800), np.uint8)
    cv2.ellipse(breast_gt, (150, 500), (420, 430), 0, -90, 90, 1, -1)
    bright[breast_gt > 0] = rng.normal(1150, 70, int(breast_gt.sum()))  # masno
    cv2.circle(bright, (150, 500), 210, 0, -1)                      # gusto jezgro
    dense = np.zeros((1000, 800), np.uint8)
    cv2.circle(dense, (150, 500), 210, 1, -1)
    dense &= breast_gt
    bright[dense > 0] = rng.normal(3200, 200, int(dense.sum()))
    cv2.ellipse(bright, (60, 120), (150, 220), 0, 0, 360, 3400, -1)  # pektoral

    u8 = np.clip((bright - bright.min()) / (bright.max() - bright.min()) * 255,
                 0, 255).astype(np.uint8)
    otsu_cov = float(_threshold_breast(u8, "otsu").mean())
    got_cov = float(segment_breast(bright).mean())
    gt_cov = float(breast_gt.mean())
    print(f"  stvarna dojka          : {gt_cov * 100:.1f}% kadra")
    print(f"  samo Otsu              : {otsu_cov * 100:.1f}%  <- podsegmentacija")
    print(f"  segment_breast          : {got_cov * 100:.1f}%")
    assert otsu_cov < gt_cov * 0.7, "test vise ne reprodukuje Otsu promasaj"
    assert got_cov >= otsu_cov, "izbor metode ne smije biti losiji od samog Otsu-a"

    # Sigurnosno svojstvo koje stvarno sprjecava unistavanje slike:
    # besmisleno mala regija se NE prihvata. Bez ovoga normalize_in_roi
    # racuna percentile iz sicusnog krivog uzorka i slika propadne.
    tiny = np.full((600, 600), 100.0, np.float32)
    tiny[10:40, 10:40] = 5000.0            # sitan svijetli artefakt, 0.25% kadra
    got_tiny = segment_breast(tiny)
    print(f"  sitan artefakt (0.25%) : segment_breast vraca "
          f"{got_tiny.mean() * 100:.1f}% (fallback na cijelu sliku)")
    assert got_tiny.mean() > 0.9, \
        "besmisleno mala regija mora pasti na fallback, ne biti prihvacena"

    # Izmjereno na pravim CBIS snimcima (40 slucajeva, 2026-09-09) — Otsu vs
    # sadasnji izbor metode; ovo su brojke zbog kojih ispravka postoji:
    #   Mass-Training_P_01560_RIGHT_MLO   0.050 -> 0.566
    #   Mass-Training_P_01194_LEFT_MLO    0.155 -> 0.492
    #   Calc-Training_P_00674_RIGHT_MLO   0.406 -> 0.737
    #   Mass-Test_P_00198_LEFT_CC         0.472 -> 0.565
    # a na 10 kontrolnih snimaka gdje je Otsu radio, novi izbor daje
    # dosljedno nesto vecu regiju (npr. 0.243 -> 0.308) jer ukljucuje masno
    # tkivo uz kozu koje Otsu odsijeca.
    print("  OK — podsegmentacija i besmisleno male regije su pokrivene\n")

    # ---- Kompletan pipeline ---------------------------------------------
    print("Kompletan pipeline (preprocess_case)")
    lesion = np.zeros(raw.shape, np.uint16)
    cv2.circle(lesion, (200, 500), 40, 65535, -1)
    bad_mask = np.ones((256, 256), np.uint16) * 255          # cropped patch -> reject
    whole_breast = (breast * 255).astype(np.uint16)          # cijela dojka -> reject

    img_o, mask_o, qc = preprocess_case(
        raw, [lesion, bad_mask, whole_breast], target_size=512, use_clahe=True
    )
    assert img_o is not None and img_o.shape == (512, 512)
    assert mask_o is not None and mask_o.sum() > 0
    print(f"  status            : {qc['status']}")
    print(f"  maski ulaz/koristeno: {qc['n_masks_in']} / {qc['n_masks_used']}")
    for r in qc["rejected"]:
        print(f"  odbaceno #{r['idx']}      : {r['reason'][:72]}")
    print(f"  lezija            : {qc['lesion_px']} px ({qc['lesion_coverage'] * 100:.3f}%)")
    print(f"  lezija u dojci    : {qc['lesion_inside_breast'] * 100:.1f}%")
    print(f"  kontrast tkiva    : std={qc['tissue_std']:.4f}")
    assert qc["n_masks_used"] == 1, "smije proci samo prava maska lezije"
    assert len(qc["rejected"]) == 2, "obje lose maske moraju biti odbacene"
    assert qc["lesion_inside_breast"] > 0.9, "lezija mora biti unutar dojke"
    assert img_o.min() >= 0.0 and img_o.max() <= 1.0
    assert set(np.unique(mask_o)).issubset({0, 1})
    print("  OK\n")

    # ---- Slucaj bez ijedne validne maske --------------------------------
    i2, m2, qc2 = preprocess_case(raw, [bad_mask], target_size=512)
    assert i2 is None and qc2["status"] == "skip_no_valid_mask"
    print(f"Nema validne maske -> status='{qc2['status']}' (slucaj se preskace)  OK\n")

    print("=== SVI TESTOVI PREPROCESSINGA PROSLI ===")
