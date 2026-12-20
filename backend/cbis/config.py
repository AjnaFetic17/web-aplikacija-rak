"""
config.py
=========
Centralna konfiguracija za CBIS DDSM 2026PT2.

SVE putanje i hiperparametri su na jednom mjestu. Nijedna druga skripta
nema hardkodirane putanje — sve ide odavde ili preko CLI argumenata.

Ako ti se disk promijeni (D: -> E: ili slicno), mijenjas SAMO ovaj fajl.
"""

from dataclasses import dataclass, field, asdict
from typing import Union
from pathlib import Path
import json
import torch


# ============================================================================
# PUTANJE DO PODATAKA
# ============================================================================

@dataclass
class CBISPaths:
    """
    Struktura koju ocekuje CBIS loader (izlaz iz cbis_ddsm_prepare.py):

        root/
            images/   00000.npy, 00001.npy, ...   float32, [0,1]
            masks/    00000.npy, 00001.npy, ...   uint8,   {0,1}
            labels.npy                            0=benigno, 1=maligno, -1=nepoznato
            metadata.csv                          (opciono)
    """
    root: str = r"D:\Ajna\CBIS_Processed-2026"

    @property
    def images(self) -> Path: return Path(self.root) / "images"
    @property
    def masks(self) -> Path:  return Path(self.root) / "masks"
    @property
    def labels(self) -> Path: return Path(self.root) / "labels.npy"
    @property
    def metadata(self) -> Path: return Path(self.root) / "metadata.csv"


@dataclass
class LIDCPaths:
    """
    Struktura koju ocekuje LIDC loader (izlaz iz prepare_dataset.py):

        image_dir/LIDC-IDRI-0001/0001_NI000_slice000.npy
        mask_dir /LIDC-IDRI-0001/0001_MA000_slice000.npy
        meta_csv  -> kolone: patient_id, original_image, mask_image,
                             is_clean, is_cancer
    """
    image_dir: str = r"D:\Ajna\LIDC-IDRI-2025\IMAGE"
    mask_dir:  str = r"D:\Ajna\LIDC-IDRI-2025\MASK"
    meta_csv:  str = r"D:\Ajna\LIDC-IDRI-2025\meta_info.csv"

    # HU windowing za CT — plucni prozor
    hu_min: float = -1200.0
    hu_max: float = 600.0


# ============================================================================
# HIPERPARAMETRI TRENINGA
# ============================================================================

@dataclass
class TrainConfig:
    # --- podaci ---
    dataset:      str   = "cbis"    # "cbis" | "lidc" | "mixed" (CBIS+LIDC)
    # Filter tipa lezije (samo CBIS): "all" | "mass" | "calc"
    #
    # Zasto postoji: mjereno na test splitu, Dice za mase je 0.43 a za
    # kalcifikacije 0.10, i taj jaz se NE zatvara kad lezija raste — sto
    # znaci da nije stvar velicine nego da su to dva razlicita zadatka.
    # Kod mase ROI ocrtava samu masu (ima vidljivu granicu); kod
    # kalcifikacija ROI ocrtava podrucje koje sadrzi raspresene mikro-
    # kalcifikacije, a granica tog podrucja nije vizualno definisana.
    #
    # MORA biti dio config-a, ne samo CLI zastavica: indeksi splita se
    # cuvaju u checkpointu i odnose se na FILTRIRANI dataset, pa
    # evaluate.py mora primijeniti isti filter da bi gledao iste uzorke.
    abnormality:  str   = "all"
    # int (kvadrat) ili "HxW" kao string. Nekvadratni kadar (npr. "320x192")
    # stedi 40% paddinga na CBIS-u jer mamografija ima odnos stranica ~0.60;
    # za mix sa LIDC-om (odnos 1.0) koristiti kvadrat, inace LIDC dobije
    # padding umjesto CBIS-a.
    #
    # Anotacija MORA postojati — bez nje dataclass ovo tretira kao obican
    # atribut klase, pa TrainConfig(target_size=...) prestane raditi.
    target_size:  Union[int, str] = 256
    val_split:    float = 0.15
    test_split:   float = 0.15
    seed:         int   = 42
    preload_ram:  bool  = True      # ucitaj cijeli dataset u RAM (brzo)

    # --- model (STROGO UNet, bez pretrained encodera) ---
    base_filters: int   = 64        # 64 -> ~31M param; 32 -> ~7.8M (za slabiji GPU)
    depth:        int   = 4         # broj down/up nivoa
    bilinear:     bool  = True      # bilinear upsample umjesto ConvTranspose
    dropout:      float = 0.5       # dropout u klasifikacijskoj glavi
    # "avg"  — globalni prosjek bottlenecka (staro ponasanje)
    # "mask" — dodatno i prosjek tezen predikcijom segmentacije, da
    #          klasifikator gleda u leziju a ne u cijelu dojku
    cls_pool:     str   = "avg"
    # Enkoder: "vanilla" (od nule, base_filters/depth) | "resnet34" | "resnet50" (ImageNet
    # pretreniran). Izmjereno da vanilla ne moze nauciti ni trening skup na
    # 1592 mase (train ~= val); pretrenirani enkoder je jedini preostali potez
    # reda +0.10 Dice. I dalje je UNet — mijenja se samo odakle enkoder krece.
    encoder:      str   = "vanilla"
    pretrained:   bool  = True
    # Pretrenirani enkoder ide na lr * encoder_lr_mult. Sa punim LR bi
    # prvih par epoha unistilo pretrenirane tezine prije nego dekoder ista nauci.
    encoder_lr_mult: float = 0.1

    # --- optimizacija ---
    batch_size:   int   = 8
    epochs:       int   = 60
    lr:           float = 1e-4
    weight_decay: float = 1e-5
    amp:          bool  = True      # mixed precision — obavezno za 4GB GPU
    amp_dtype:    str   = "auto"    # "auto" | "bf16" | "fp16" — vidi select_amp_dtype
    grad_clip:    float = 1.0
    num_workers:  int   = 0         # Windows + preload_ram => MORA 0

    # --- loss ---
    seg_weight:   float = 0.7
    cls_weight:   float = 0.3
    dice_weight:  float = 0.5       # unutar seg lossa: dice vs focal
    focal_alpha:  float = 0.75
    focal_gamma:  float = 2.0

    # --- scheduler / early stopping ---
    scheduler:    str   = "plateau"  # "plateau" | "cosine" | "none"
    patience:     int   = 7          # za ReduceLROnPlateau
    early_stop:   int   = 20         # stani ako nema napretka N epoha
    min_lr:       float = 1e-7

    # --- izbor najboljeg modela ---
    monitor:      str   = "val_dice"  # "val_dice" | "val_loss" | "val_composite"

    # --- izlaz ---
    out_dir:      str   = "runs"
    run_name:     str   = ""         # prazno => auto (dataset + timestamp)

    def to_json(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @staticmethod
    def from_json(path) -> "TrainConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f for f in TrainConfig.__dataclass_fields__}
        return TrainConfig(**{k: v for k, v in data.items() if k in known})


# ============================================================================
# DEVICE
# ============================================================================

def get_device(prefer_cuda: bool = True, verbose: bool = True) -> torch.device:
    """
    Vraca CUDA device ako je dostupan, inace CPU.
    Ispisuje detalje o GPU-u da odmah vidis da li stvarno radi na kartici.
    """
    if prefer_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        if verbose:
            idx  = torch.cuda.current_device()
            name = torch.cuda.get_device_name(idx)
            total = torch.cuda.get_device_properties(idx).total_memory / 1024**3
            print(f"[DEVICE] CUDA aktivan -> {name} ({total:.1f} GB VRAM)")
            print(f"[DEVICE] torch {torch.__version__}  |  CUDA runtime {torch.version.cuda}")
        # cudnn autotuner — brze konvolucije kad je input size fiksan
        torch.backends.cudnn.benchmark = True
        return device

    device = torch.device("cpu")
    if verbose:
        if prefer_cuda:
            print("[DEVICE] UPOZORENJE: CUDA nije dostupna — padam na CPU (bice sporo!)")
            print("[DEVICE] Provjeri: python -c \"import torch; print(torch.cuda.is_available())\"")
        else:
            print("[DEVICE] CPU (eksplicitno trazen)")
    return device


# ============================================================================
# ODABIR AMP TIPA — sa stvarnom numerickom provjerom
# ============================================================================

def _amp_dtype_is_sane(device, dtype, tol=0.05) -> bool:
    """
    Provjerava da li konvolucije u datom tipu daju isti rezultat kao fp32.

    Zasto ovo uopste postoji: na ovoj masini (T550, Turing SM 7.5) cuDNN
    fp16 konvolucija vraca NaN za sasvim bezopasan ulaz — |max| ulaza 4.65,
    tezine standardno inicijalizovane, teorijski maksimum izlaza ~1400, sto
    je daleko ispod fp16 granice od 65504. U fp32 isti racun daje 7.44.
    Dakle nije prelijevanje nego greska u cuDNN/driver kombinaciji.

    Posljedica ako se ne provjerava: loss postane NaN u prvom batchu, model
    ne uci nista, a nista u logu ne kaze zasto. Zato radije potrosimo pola
    sekunde na provjeru nego sat vremena na trening koji ne moze uspjeti.
    """
    if device.type != "cuda":
        return False
    try:
        torch.manual_seed(0)
        # Dublji stog konvolucija — jedna izolovana konvolucija zna proci
        # i kad mreza pada, jer cuDNN bira drugi algoritam po obliku ulaza.
        x = torch.rand(4, 1, 64, 64, device=device)
        convs = [
            torch.nn.Conv2d(1, 32, 3, padding=1, bias=False).to(device),
            torch.nn.Conv2d(32, 128, 3, padding=1, bias=False).to(device),
            torch.nn.Conv2d(128, 128, 3, padding=1, bias=False).to(device),
            torch.nn.Conv2d(128, 64, 3, padding=1, bias=False).to(device),
        ]
        for c in convs:
            torch.nn.init.kaiming_normal_(c.weight, mode="fan_out", nonlinearity="relu")

        def forward(cast):
            with torch.autocast("cuda", dtype=dtype, enabled=cast):
                h = x
                for c in convs:
                    h = torch.relu(c(h))
                return h.float()

        ref = forward(False)
        got = forward(True)
        if not torch.isfinite(got).all():
            return False
        scale = ref.abs().max().clamp(min=1e-6)
        return bool(((got - ref).abs().max() / scale).item() < tol)
    except Exception:
        return False


def select_amp_dtype(device, prefer="auto", verbose=True):
    """
    Bira tip za mixed precision i provjerava da stvarno radi na ovoj masini.

    prefer : "auto" — bf16 ako radi, inace fp16, inace bez AMP-a
             "bf16" / "fp16" — forsiraj, ali i dalje provjeri

    Vraca (dtype ili None, koristi_grad_scaler: bool)
    None znaci: AMP se iskljucuje, trening ide u punom fp32.

    bf16 ima isti opseg eksponenta kao fp32 pa prelijevanje nije moguce po
    konstrukciji; zato mu i ne treba GradScaler. fp16 je nesto brzi na
    Turingu, ali samo ako je numericki ispravan.
    """
    if device.type != "cuda":
        if verbose:
            print("[AMP] CPU — mixed precision se ne koristi")
        return None, False

    order = {
        "auto": ["bf16", "fp16"],
        "bf16": ["bf16"],
        "fp16": ["fp16"],
    }.get(prefer, ["bf16", "fp16"])

    for name in order:
        if name == "bf16" and not torch.cuda.is_bf16_supported():
            if verbose:
                print("[AMP] bf16 nije podrzan na ovom GPU-u")
            continue
        dtype = torch.bfloat16 if name == "bf16" else torch.float16
        if _amp_dtype_is_sane(device, dtype):
            if verbose:
                print(f"[AMP] {name} — provjereno, konvolucije se slazu sa fp32")
            return dtype, (name == "fp16")
        if verbose:
            print(f"[AMP] {name} PADA numericku provjeru na ovom GPU-u "
                  f"(daje NaN ili odstupa od fp32) — preskacem")

    if verbose:
        print("[AMP] nijedan tip nije prosao — trening ide u punom fp32 "
              "(sporije, ali tacno)")
    return None, False


DEFAULT_CBIS = CBISPaths()
DEFAULT_LIDC = LIDCPaths()
