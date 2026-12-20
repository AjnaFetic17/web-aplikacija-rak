"""
metrics.py
==========
Metrike za segmentaciju i klasifikaciju.

ISPRAVKA U ODNOSU NA STARU VERZIJU
----------------------------------
Stari kod je racunao Dice po batchu pa uzimao prosjek epoha:

    for batch in loader:
        dice_sum += dice(batch)
    dice = dice_sum / len(loader)          # <- POGRESNO

To daje napuhan broj. Batch u kojem je maska prazna ili skoro prazna dobije
Dice ~1.0 zahvaljujuci smooth clanu, i povuce prosjek gore. Rezultat: Dice
0.55 na ekranu, a stvarni 0.35.

Ovdje akumuliramo SIROVE brojace (intersection, union, TP/FP/FN) preko
cijelog skupa pa Dice racunamo tek na kraju. To je "global" ili "dataset-level"
Dice — broj koji se prijavljuje u radovima.

Racunamo oba:
    dice        — globalni (glavni, za izvjestavanje)
    dice_per_img — prosjek po slici (za poredjenje sa starim rezultatima)
"""

import numpy as np
import torch


# ============================================================================
# AKUMULATOR ZA SEGMENTACIJU
# ============================================================================

class SegmentationMeter:
    """
    Akumulira segmentacijske brojace preko cijelog skupa.

    Koristenje:
        meter = SegmentationMeter(threshold=0.5)
        for images, masks, labels in loader:
            seg_logits, _ = model(images)
            meter.update(seg_logits, masks)
        rezultati = meter.compute()
    """

    def __init__(self, threshold=0.5, smooth=1e-6):
        self.threshold = threshold
        self.smooth = smooth
        self.reset()

    def reset(self):
        self.tp = 0.0          # true positive piksela
        self.fp = 0.0
        self.fn = 0.0
        self.tn = 0.0
        self.per_image_dice = []
        self.per_image_iou = []
        self.n_images = 0

    @torch.no_grad()
    def update(self, seg_logits, seg_true):
        """
        seg_logits : (B, 1, H, W) logiti (ili vec vjerovatnoce ako su u [0,1])
        seg_true   : (B, 1, H, W) float {0,1}
        """
        prob = torch.sigmoid(seg_logits.float())
        pred = (prob > self.threshold).float()
        true = (seg_true.float() > 0.5).float()

        b = pred.shape[0]
        p = pred.reshape(b, -1)
        t = true.reshape(b, -1)

        tp = (p * t).sum(dim=1)
        fp = (p * (1 - t)).sum(dim=1)
        fn = ((1 - p) * t).sum(dim=1)
        tn = ((1 - p) * (1 - t)).sum(dim=1)

        # Globalni brojaci
        self.tp += tp.sum().item()
        self.fp += fp.sum().item()
        self.fn += fn.sum().item()
        self.tn += tn.sum().item()

        # Per-image (za poredjenje / distribuciju)
        d = (2 * tp + self.smooth) / (2 * tp + fp + fn + self.smooth)
        i = (tp + self.smooth) / (tp + fp + fn + self.smooth)
        self.per_image_dice.extend(d.cpu().tolist())
        self.per_image_iou.extend(i.cpu().tolist())
        self.n_images += b

    def compute(self):
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        s = self.smooth
        return {
            # Glavne metrike — globalne, preko cijelog skupa
            "dice":        (2 * tp + s) / (2 * tp + fp + fn + s),
            "iou":         (tp + s) / (tp + fp + fn + s),
            "precision":   (tp + s) / (tp + fp + s),   # od oznacenog, koliko je tacno
            "recall":      (tp + s) / (tp + fn + s),   # od stvarne lezije, koliko smo nasli
            "specificity": (tn + s) / (tn + fp + s),
            # Prosjek po slici — poredjenje sa starim brojkama
            "dice_per_img": float(np.mean(self.per_image_dice)) if self.per_image_dice else 0.0,
            "iou_per_img":  float(np.mean(self.per_image_iou)) if self.per_image_iou else 0.0,
            "dice_std":     float(np.std(self.per_image_dice)) if self.per_image_dice else 0.0,
            "n_images":     self.n_images,
        }


# ============================================================================
# AKUMULATOR ZA KLASIFIKACIJU
# ============================================================================

class ClassificationMeter:
    """
    Akumulira predikcije klasifikacije. Cuva sve vjerovatnoce da bi mogao
    naknadno racunati AUC i traziti optimalni prag.
    """

    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.probs = []
        self.trues = []

    @torch.no_grad()
    def update(self, cls_logits, cls_true):
        """
        cls_logits : (B,) logiti
        cls_true   : (B,) float {0,1}
        """
        prob = torch.sigmoid(cls_logits.float().reshape(-1))
        self.probs.extend(prob.cpu().tolist())
        self.trues.extend(cls_true.float().reshape(-1).cpu().tolist())

    def compute(self, threshold=None):
        thr = self.threshold if threshold is None else threshold
        if not self.probs:
            return {k: 0.0 for k in
                    ["accuracy", "sensitivity", "specificity", "precision",
                     "f1", "auc", "balanced_accuracy", "threshold", "n"]}

        y = np.array(self.trues)
        p = np.array(self.probs)
        yhat = (p > thr).astype(float)

        tp = float(((yhat == 1) & (y == 1)).sum())
        tn = float(((yhat == 0) & (y == 0)).sum())
        fp = float(((yhat == 1) & (y == 0)).sum())
        fn = float(((yhat == 0) & (y == 1)).sum())
        s = 1e-9

        sens = tp / (tp + fn + s)       # recall / osjetljivost — nadjeni tumori
        spec = tn / (tn + fp + s)       # specificnost — tacno prepoznati zdravi
        prec = tp / (tp + fp + s)

        return {
            "accuracy":          (tp + tn) / (tp + tn + fp + fn + s),
            "sensitivity":       sens,
            "specificity":       spec,
            "precision":         prec,
            "f1":                2 * prec * sens / (prec + sens + s),
            "balanced_accuracy": 0.5 * (sens + spec),
            "auc":               roc_auc(y, p),
            "threshold":         float(thr),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "n": int(len(y)),
        }

    def best_threshold(self, metric="balanced_accuracy", grid=None):
        """
        Trazi prag koji maksimizira zadanu metriku.

        Bitno kod nebalansiranog dataseta: prag 0.5 je proizvoljan. Ako je
        60% uzoraka benigno, model sa pos_weight-om cesto ima optimum na
        0.35-0.45. Prag se bira na VALIDACIJSKOM skupu i onda se fiksira
        za test — nikad se ne bira na testu.
        """
        if grid is None:
            grid = np.linspace(0.05, 0.95, 91)
        best_thr, best_val = 0.5, -1.0
        for thr in grid:
            val = self.compute(threshold=thr).get(metric, 0.0)
            if val > best_val:
                best_val, best_thr = val, float(thr)
        return best_thr, best_val


# ============================================================================
# ROC AUC (bez sklearn zavisnosti)
# ============================================================================

def roc_auc(y_true, y_score):
    """
    AUC preko rank statistike (Mann-Whitney U). Ispravno rjesava izjednacene
    vrijednosti (ties) koristeci prosjecne rangove.

    Vraca 0.5 ako postoji samo jedna klasa (AUC tada nije definisan).
    """
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)

    n_pos = float((y == 1).sum())
    n_neg = float((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=float)

    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0        # rangovi krecu od 1
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1

    sum_ranks_pos = ranks[y == 1].sum()
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def roc_curve_points(y_true, y_score, n_points=200):
    """Vraca (fpr, tpr) tacke za crtanje ROC krive."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    thresholds = np.unique(np.concatenate([[0.0], np.linspace(0, 1, n_points), [1.0]]))[::-1]

    fpr, tpr = [], []
    n_pos = max((y == 1).sum(), 1)
    n_neg = max((y == 0).sum(), 1)
    for thr in thresholds:
        yhat = (s >= thr).astype(float)
        tpr.append(((yhat == 1) & (y == 1)).sum() / n_pos)
        fpr.append(((yhat == 1) & (y == 0)).sum() / n_neg)
    return np.array(fpr), np.array(tpr)


# ============================================================================
# BRZE METRIKE ZA PROGRESS BAR (per-batch, samo za prikaz)
# ============================================================================

@torch.no_grad()
def quick_dice(seg_logits, seg_true, threshold=0.5):
    """Dice jednog batcha — SAMO za tqdm prikaz, ne za izvjestavanje."""
    pred = (torch.sigmoid(seg_logits.float()) > threshold).float()
    true = (seg_true.float() > 0.5).float()
    inter = (pred * true).sum()
    denom = pred.sum() + true.sum()
    return ((2 * inter + 1e-6) / (denom + 1e-6)).item()


def format_metrics(seg=None, cls=None, prefix=""):
    """Jedan citljiv red za log."""
    parts = []
    if seg:
        parts.append(f"dice={seg['dice']:.4f} iou={seg['iou']:.4f} "
                     f"prec={seg['precision']:.3f} rec={seg['recall']:.3f}")
    if cls:
        parts.append(f"acc={cls['accuracy']:.4f} auc={cls['auc']:.4f} "
                     f"sens={cls['sensitivity']:.3f} spec={cls['specificity']:.3f}")
    return prefix + "  |  ".join(parts)


# ============================================================================
# SELF-TEST  ->  python metrics.py
# ============================================================================

if __name__ == "__main__":
    print("=== Test metrics.py ===\n")

    # --- 1. Segmentacija: savrsena predikcija ---
    m = SegmentationMeter()
    true = torch.zeros(4, 1, 32, 32)
    true[:, :, 10:20, 10:20] = 1.0
    m.update((true * 2 - 1) * 20, true)
    r = m.compute()
    print(f"Savrsena segmentacija : dice={r['dice']:.4f} iou={r['iou']:.4f}")
    assert r["dice"] > 0.999 and r["iou"] > 0.999

    # --- 2. "Sve pozadina" ---
    m.reset()
    m.update(torch.full_like(true, -20.0), true)
    r = m.compute()
    print(f"Sve pozadina          : dice={r['dice']:.4f}  (mora biti ~0)")
    assert r["dice"] < 0.01, "prazna predikcija ne smije dobiti visok Dice"

    # --- 3. KLJUCNI TEST: globalni vs per-image Dice ---
    # Slika A: velika lezija, savrseno pogodjena.
    # Slika B: sitna lezija, potpuno promasena.
    # Per-image prosjek kaze ~0.50; globalni Dice je znatno nizi jer
    # ne dozvoljava da velika slika sakrije promasaj na maloj.
    m.reset()
    tA = torch.zeros(1, 1, 64, 64); tA[:, :, 10:50, 10:50] = 1.0   # 1600 px
    tB = torch.zeros(1, 1, 64, 64); tB[:, :, 5:9, 5:9] = 1.0       # 16 px
    m.update((tA * 2 - 1) * 20, tA)                 # pogodak
    m.update(torch.full_like(tB, -20.0), tB)        # promasaj
    r = m.compute()
    print(f"Mix pogodak/promasaj  : dice_global={r['dice']:.4f}  "
          f"dice_per_img={r['dice_per_img']:.4f}")
    assert r["dice_per_img"] > 0.49, "per-image prosjek treba biti ~0.5"
    assert r["dice"] > r["dice_per_img"], "u ovom slucaju global > per-img"

    # Obrnut slucaj: velika promasena, sitna pogodjena -> global mnogo nizi
    m.reset()
    m.update(torch.full_like(tA, -20.0), tA)        # promasaj velike
    m.update((tB * 2 - 1) * 20, tB)                 # pogodak sitne
    r2 = m.compute()
    print(f"Obrnuto               : dice_global={r2['dice']:.4f}  "
          f"dice_per_img={r2['dice_per_img']:.4f}  <- stari kod bi prijavio 0.50")
    assert r2["dice"] < 0.05, "globalni Dice mora otkriti promasaj velike lezije"

    # --- 4. Klasifikacija ---
    c = ClassificationMeter()
    logits = torch.tensor([-3.0, 2.0, 3.0, -2.0, 1.0, -1.0])
    trues  = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    c.update(logits, trues)
    rc = c.compute()
    print(f"\nSavrsena klasifikacija: acc={rc['accuracy']:.4f} auc={rc['auc']:.4f} "
          f"sens={rc['sensitivity']:.3f} spec={rc['specificity']:.3f}")
    assert rc["accuracy"] > 0.99 and rc["auc"] > 0.99

    # --- 5. AUC granicni slucajevi ---
    assert abs(roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) - 1.0) < 1e-9
    assert abs(roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) - 0.0) < 1e-9
    assert abs(roc_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) - 0.5) < 1e-9   # ties
    assert roc_auc([1, 1, 1], [0.2, 0.5, 0.9]) == 0.5                      # jedna klasa
    print("AUC granicni slucajevi: OK (savrsen=1.0, obrnut=0.0, ties=0.5, 1 klasa=0.5)")

    # --- 6. Trazenje optimalnog praga ---
    c2 = ClassificationMeter()
    # Model pomjeren nadole — optimum NIJE na 0.5
    c2.update(torch.tensor([-4.0, -3.5, -0.5, -0.2, -3.0, -4.5]),
              torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 0.0]))
    thr, val = c2.best_threshold()
    at_half = c2.compute(0.5)["balanced_accuracy"]
    print(f"Optimalni prag        : {thr:.3f} (bal_acc={val:.3f})  "
          f"vs prag 0.5 (bal_acc={at_half:.3f})")
    assert val >= at_half

    # --- 7. Batch=1 ---
    c3 = ClassificationMeter()
    c3.update(torch.tensor([1.5]), torch.tensor([1.0]))
    assert c3.compute()["n"] == 1
    print("Batch=1               : OK")

    print("\n=== SVI TESTOVI METRIKA PROSLI ===")
