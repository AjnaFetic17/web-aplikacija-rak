"""
losses.py
=========
Loss funkcije za zajednicki trening segmentacije i klasifikacije.

Sve rade na LOGITIMA — nikad na vjerovatnocama. To je razlika u odnosu na
staru verziju, gdje je model imao Sigmoid pa je loss radio log(p/(1-p)) da
vrati logit nazad. Ta inverzija:
  - gubi preciznost kod p blizu 0 ili 1,
  - pukne u NaN pri mixed-precision (fp16) treningu,
  - dvostruko racuna isti eksponent.

Problem koji rjesavamo — ekstremni class imbalance:
  CBIS-DDSM: lezija zauzima 1-3% piksela, pozadina 97-99%.
  LIDC-IDRI: nodul zauzima jos manje, ~0.1-1% piksela.
  Obican BCE nauci "sve je pozadina" jer to vec daje 98% tacnosti.

Rjesenje = Dice (mjeri preklapanje, imun na imbalance)
         + Focal (potiskuje lake primjere, fokusira se na tesku leziju)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# SEGMENTACIJSKI LOSS-EVI
# ============================================================================

class DiceLoss(nn.Module):
    """
    Soft Dice loss — direktno optimizira Dice koeficijent.

    Racuna se PO UZORKU pa se usrednjava (batch-wise), a ne preko cijelog
    batcha odjednom. Razlika je bitna: kod batch-wise racunanja jedan uzorak
    sa velikom lezijom "proguta" doprinos uzoraka sa sitnim lezijama.
    """

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, target):
        prob = torch.sigmoid(logits)
        b = prob.shape[0]
        p = prob.reshape(b, -1)
        t = target.reshape(b, -1)

        inter = (p * t).sum(dim=1)
        denom = p.sum(dim=1) + t.sum(dim=1)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al., 2017) na logitima.

        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    alpha : tezina pozitivne klase (lezije). 0.75 => lezija 3x vaznija.
    gamma : jacina fokusiranja. 0 = obicni BCE, 2 = standardni Focal.

    Implementirano preko binary_cross_entropy_with_logits, koji interno
    koristi log-sum-exp trik — stabilno i u fp16.
    """

    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        # p_t = p ako je target 1, inace 1-p.  exp(-bce) == p_t (identitet)
        p_t = torch.exp(-bce)
        alpha_t = self.alpha * target + (1.0 - self.alpha) * (1.0 - target)
        focal = alpha_t * (1.0 - p_t).pow(self.gamma) * bce
        return focal.mean()


class TverskyLoss(nn.Module):
    """
    Tversky loss — generalizacija Dice-a sa odvojenim tezinama za FP i FN.

        beta > alpha  =>  jace kaznjava FALSE NEGATIVE (propustene lezije)

    Korisno u medicini: propustiti tumor je gore nego lazno ga oznaciti.
    Nije u default pipeline-u, ali stoji ovdje ako zelis eksperimentisati
    (train.py --seg-loss tversky).
    """

    def __init__(self, alpha=0.3, beta=0.7, smooth=1.0):
        super().__init__()
        self.alpha, self.beta, self.smooth = alpha, beta, smooth

    def forward(self, logits, target):
        prob = torch.sigmoid(logits)
        b = prob.shape[0]
        p = prob.reshape(b, -1)
        t = target.reshape(b, -1)

        tp = (p * t).sum(dim=1)
        fp = (p * (1 - t)).sum(dim=1)
        fn = ((1 - p) * t).sum(dim=1)

        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return 1.0 - tversky.mean()


# ============================================================================
# KOMBINOVANI LOSS (segmentacija + klasifikacija)
# ============================================================================

class SegClsLoss(nn.Module):
    """
    Ukupni loss = seg_weight * seg_loss + cls_weight * cls_loss

    seg_loss = dice_weight * Dice + (1 - dice_weight) * Focal
    cls_loss = BCEWithLogits sa pos_weight (koriguje benigno/maligno nebalans)

    Parametri
    ---------
    seg_weight, cls_weight : float
        Odnos vaznosti dvije glave. Default 0.7 / 0.3 — segmentacija je
        tezi zadatak pa dobija vise tezine.
    dice_weight : float
        Odnos Dice vs Focal unutar segmentacijskog lossa.
    focal_alpha, focal_gamma : float
        Parametri Focal lossa.
    pos_weight : float
        n_benigno / n_maligno iz TRAIN skupa. Racuna se automatski u train.py.
    seg_loss_type : str
        "dice_focal" (default) | "tversky_focal" | "dice" | "focal" | "bce"

    Vraca
    -----
    (total, seg_loss, cls_loss) — sve kao skalarni tenzori
    """

    def __init__(self, seg_weight=0.7, cls_weight=0.3, dice_weight=0.5,
                 focal_alpha=0.75, focal_gamma=2.0, pos_weight=1.0,
                 seg_loss_type="dice_focal"):
        super().__init__()
        self.seg_weight    = seg_weight
        self.cls_weight    = cls_weight
        self.dice_weight   = dice_weight
        self.seg_loss_type = seg_loss_type

        self.dice    = DiceLoss(smooth=1.0)
        self.focal   = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.tversky = TverskyLoss(alpha=0.3, beta=0.7)

        # register_buffer => pos_weight ide na GPU zajedno sa .to(device),
        # bez potrebe da rekonstruisemo loss objekat kao u staroj verziji.
        self.register_buffer("pos_weight", torch.tensor([float(pos_weight)]))

    def _seg_loss(self, seg_logits, seg_true):
        t = self.seg_loss_type
        if t == "dice":
            return self.dice(seg_logits, seg_true)
        if t == "focal":
            return self.focal(seg_logits, seg_true)
        if t == "bce":
            return F.binary_cross_entropy_with_logits(seg_logits, seg_true)
        if t == "tversky_focal":
            return (self.dice_weight * self.tversky(seg_logits, seg_true)
                    + (1 - self.dice_weight) * self.focal(seg_logits, seg_true))
        # default: dice_focal
        return (self.dice_weight * self.dice(seg_logits, seg_true)
                + (1 - self.dice_weight) * self.focal(seg_logits, seg_true))

    def forward(self, seg_logits, seg_true, cls_logits, cls_true):
        """
        seg_logits : (B, 1, H, W)  logiti
        seg_true   : (B, 1, H, W)  float {0,1}
        cls_logits : (B,)          logiti
        cls_true   : (B,)          float {0,1}; -1 = "ignorisi" (npr. isjecak bez
                     lezije — nema sta klasifikovati, oznaka slike bi bila sum)
        """
        seg_loss = self._seg_loss(seg_logits, seg_true)

        cls_logits = cls_logits.reshape(-1)     # reshape, ne squeeze —
        cls_true   = cls_true.reshape(-1)       # squeeze() puca kad je batch=1
        valid = cls_true >= 0
        if bool(valid.all()):
            cls_loss = F.binary_cross_entropy_with_logits(
                cls_logits, cls_true, pos_weight=self.pos_weight)
        elif bool(valid.any()):
            cls_loss = F.binary_cross_entropy_with_logits(
                cls_logits[valid], cls_true[valid], pos_weight=self.pos_weight)
        else:
            cls_loss = cls_logits.sum() * 0.0   # graf ostaje povezan

        total = self.seg_weight * seg_loss + self.cls_weight * cls_loss
        return total, seg_loss, cls_loss


# ============================================================================
# SELF-TEST  ->  python losses.py
# ============================================================================

if __name__ == "__main__":
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    B, H, W = 4, 64, 64

    # Realisticna maska: lezija ~2% piksela
    seg_true = torch.zeros(B, 1, H, W, device=device)
    seg_true[:, :, 28:36, 28:36] = 1.0
    cls_true = torch.tensor([0.0, 1.0, 1.0, 0.0], device=device)
    print(f"Pokrivenost maske: {seg_true.mean().item() * 100:.2f}% piksela\n")

    # 1) Savrsena predikcija -> loss mora biti blizu 0
    perfect_seg = (seg_true * 2 - 1) * 20.0            # +-20 logit
    perfect_cls = (cls_true * 2 - 1) * 20.0
    crit = SegClsLoss(pos_weight=1.0).to(device)
    tot, sl, cl = crit(perfect_seg, seg_true, perfect_cls, cls_true)
    print(f"Savrsena predikcija : total={tot.item():.6f} seg={sl.item():.6f} cls={cl.item():.6f}")
    assert tot.item() < 0.02, "savrsena predikcija bi trebala dati ~0 loss"

    # 2) Najgora predikcija -> loss mora biti velik
    tot_bad, sl_bad, cl_bad = crit(-perfect_seg, seg_true, -perfect_cls, cls_true)
    print(f"Najgora predikcija  : total={tot_bad.item():.4f} seg={sl_bad.item():.4f} cls={cl_bad.item():.4f}")
    assert tot_bad.item() > tot.item(), "los loss mora biti veci od dobrog"

    # 3) "Sve je pozadina" — klasicna zamka kod imbalance-a
    all_bg = torch.full_like(seg_true, -20.0)
    tot_bg, sl_bg, _ = crit(all_bg, seg_true, perfect_cls, cls_true)
    print(f"Sve pozadina        : seg_loss={sl_bg.item():.4f}  (mora biti ~1.0, ne ~0)")
    assert sl_bg.item() > 0.4, "Dice mora kazniti degenerativno rjesenje 'sve pozadina'"

    # 4) Batch = 1 (stara verzija je ovdje pucala zbog squeeze())
    crit(perfect_seg[:1], seg_true[:1], perfect_cls[:1], cls_true[:1])
    print("Batch=1             : OK (nema squeeze() bug-a)")

    # 5) Gradijenti teku
    logits = torch.randn(B, 1, H, W, device=device, requires_grad=True)
    cl_lg  = torch.randn(B, device=device, requires_grad=True)
    t, _, _ = crit(logits, seg_true, cl_lg, cls_true)
    t.backward()
    assert logits.grad is not None and cl_lg.grad is not None
    assert torch.isfinite(logits.grad).all(), "NaN/Inf u gradijentima"
    print("Gradijenti          : OK (konacni, teku kroz obje glave)")

    # 6) Mixed precision (fp16) — glavni razlog zasto radimo na logitima
    if device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            t16, s16, c16 = crit(logits, seg_true, cl_lg, cls_true)
        assert torch.isfinite(t16), "loss pukao u fp16"
        print(f"AMP fp16            : OK (total={t16.item():.4f}, bez NaN)")

    # 7) Sve varijante seg lossa
    print()
    for lt in ["dice_focal", "tversky_focal", "dice", "focal", "bce"]:
        c = SegClsLoss(pos_weight=1.5, seg_loss_type=lt).to(device)
        t, s, cc = c(logits, seg_true, cl_lg, cls_true)
        assert torch.isfinite(t)
        print(f"  seg_loss_type={lt:<14} total={t.item():.4f}  seg={s.item():.4f}")

    # 8) pos_weight ide na GPU sa .to(device)
    c = SegClsLoss(pos_weight=2.0).to(device)
    assert c.pos_weight.device.type == device.type, "pos_weight nije presao na device"
    print(f"\npos_weight na {c.pos_weight.device} : OK")

    print("\n=== SVI TESTOVI LOSS-A PROSLI ===")
