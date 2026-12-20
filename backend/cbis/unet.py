"""
unet.py
=======
STROGO UNet (Ronneberger et al., 2015) sa dvije glave:

    1. Segmentacijska glava  -> maska lezije    (B, 1, H, W)  LOGITI
    2. Klasifikacijska glava -> benigno/maligno (B,)          LOGIT

Nema pretrained encodera, nema ResNet-a, nema transformera — cista UNet
arhitektura: encoder -> bottleneck -> decoder sa skip konekcijama.

VAZNO — model vraca LOGITE, ne vjerovatnoce.
    Zasto: BCEWithLogitsLoss i logit-based focal loss su numericki stabilni.
    Stara verzija je imala Sigmoid u modelu pa ga invertovala nazad u logit
    (log(p/(1-p))) unutar lossa — to gubi preciznost i lako pukne u NaN pri
    mixed-precision treningu. Ovdje sigmoid ide TEK pri evaluaciji/inferenci.

    Za vjerovatnoce koristi:  model.predict(x)  ili  torch.sigmoid(logits)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# GRADIVNI BLOKOVI
# ============================================================================

class DoubleConv(nn.Module):
    """(Conv3x3 -> BatchNorm -> ReLU) x2 — osnovni blok UNet-a."""

    def __init__(self, in_ch, out_ch, mid_ch=None):
        super().__init__()
        mid_ch = mid_ch or out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """MaxPool 2x2 -> DoubleConv. Jedan silazni nivo encodera."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.pool_conv(x)


class Up(nn.Module):
    """
    Upsample -> concat sa skip konekcijom -> DoubleConv.
    Jedan uzlazni nivo decodera.

    bilinear=True  : nn.Upsample — bez parametara, brze, manje VRAM-a
    bilinear=False : ConvTranspose2d — uci upsampling, vise parametara
    """

    def __init__(self, in_ch, out_ch, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_ch, out_ch, mid_ch=in_ch // 2)
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # Padding za slucaj neparnih dimenzija (npr. ulaz 250x250)
        dy = skip.size(2) - x.size(2)
        dx = skip.size(3) - x.size(3)
        if dy or dx:
            x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


# ============================================================================
# GLAVNI MODEL
# ============================================================================

class UNetSegCls(nn.Module):
    """
    UNet sa segmentacijskom i klasifikacijskom glavom.

    Parametri
    ---------
    in_channels : int
        Broj ulaznih kanala. 1 za grayscale — i mamografija i CT su 1-kanalni,
        zato isti model radi i na CBIS-DDSM i na LIDC-IDRI.
    n_classes : int
        Broj segmentacijskih klasa. 1 = binarna maska lezije.
    base_filters : int
        Broj filtera u prvom nivou. 64 = klasicni UNet (~31M param).
        32 = "tanki" UNet (~7.8M param) — koristi ako je VRAM tijesan.
    depth : int
        Broj down/up nivoa. 4 = klasicni UNet (256 -> 16 u bottlenecku).
    bilinear : bool
        Tip upsamplinga u decoderu.
    dropout : float
        Dropout u klasifikacijskoj glavi (dataset je mali — treba regularizacija).

    Izlaz
    -----
    seg_logits : (B, n_classes, H, W)
    cls_logits : (B,)

    Klasifikacija se cita iz BOTTLENECKA, ne iz decodera. Bottleneck sadrzi
    najapstraktnije feature-e (tekstura, oblik, spikulacije) — tacno ono sto
    razlikuje benignu od maligne lezije. Decoder je specijalizovan za piksel-
    precizne granice, sto za globalnu dijagnozu nije korisno.
    """

    def __init__(self, in_channels=1, n_classes=1, base_filters=64,
                 depth=4, bilinear=True, dropout=0.5, cls_pool="avg"):
        super().__init__()
        self.in_channels  = in_channels
        self.n_classes    = n_classes
        self.base_filters = base_filters
        self.depth        = depth
        self.bilinear     = bilinear

        f = base_filters
        factor = 2 if bilinear else 1

        # --- ENCODER ----------------------------------------------------
        self.inc = DoubleConv(in_channels, f)

        self.downs = nn.ModuleList()
        ch = f
        for i in range(depth):
            out_ch = f * (2 ** (i + 1))
            # Najdublji nivo se dijeli sa `factor` kad je bilinear, jer
            # bilinear Up ne smanjuje kanale prije concat-a.
            if i == depth - 1:
                out_ch //= factor
            self.downs.append(Down(ch, out_ch))
            ch = out_ch

        self.bottleneck_ch = ch   # broj kanala na dnu — treba klasifikatoru

        # --- DECODER ----------------------------------------------------
        # Za nivo i (od depth-1 do 0):
        #   in_ch  = f * 2^(i+1)          (skip kanali + upsamplovani kanali)
        #   out_ch = f * 2^i // factor    osim na zadnjem nivou gdje je f
        self.ups = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            in_ch  = f * (2 ** (i + 1))
            out_ch = (f * (2 ** i)) // factor if i > 0 else f
            self.ups.append(Up(in_ch, out_ch, bilinear))

        # --- SEGMENTACIJSKA GLAVA ---------------------------------------
        self.outc = nn.Conv2d(f, n_classes, kernel_size=1)

        # --- KLASIFIKACIJSKA GLAVA (iz bottlenecka) ---------------------
        #
        # cls_pool="avg"  : globalni prosjek preko cijelog bottlenecka
        # cls_pool="mask" : prosjek TEZEN predikcijom segmentacije + globalni
        #
        # ZASTO "mask" POSTOJI
        # Lezija zauzima ~0.4% piksela mamografije. Globalni prosjek je dakle
        # 99.6% zdravog tkiva i 0.4% lezije — signal na osnovu kojeg treba
        # odluciti benigno/maligno je razrijedjen do nevidljivosti. Zato
        # klasifikator uzima i prosjek tezen tim gdje je segmentacijska glava
        # nasla leziju, pa gleda BAS u nju.
        #
        # Globalni prosjek se zadrzava uz to, ne umjesto: na pocetku treninga
        # segmentacija je jos smece, pa bi model bez njega gledao u nasumicno
        # mjesto. Ovako moze da se osloni na globalni dok segmentacija ne
        # proradi, pa postepeno prelazi na lokalni.
        #
        # Tezina se DETACHUJE — klasifikacijski gradijent ne smije pomjerati
        # segmentaciju. Inace bi klasifikator mogao "namjestiti" masku tako da
        # njemu odgovara, a maska je ovdje i sama isporucuka.
        self.cls_pool = cls_pool
        feat_ch = self.bottleneck_ch * (2 if cls_pool == "mask" else 1)

        self.classifier = nn.Sequential(
            nn.BatchNorm1d(feat_ch),
            nn.Linear(feat_ch, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        self._init_weights()

    def _pool_features(self, bottleneck, seg_logits):
        """Bottleneck -> vektor osobina za klasifikator."""
        gap = F.adaptive_avg_pool2d(bottleneck, 1).flatten(1)     # (B, C)
        if self.cls_pool != "mask":
            return gap

        # Predikcija segmentacije kao tezina, smanjena na velicinu bottlenecka
        attn = torch.sigmoid(seg_logits.detach().float())
        if attn.shape[1] > 1:
            attn = attn.mean(dim=1, keepdim=True)
        attn = F.adaptive_avg_pool2d(attn, bottleneck.shape[-2:])
        attn = attn.to(bottleneck.dtype)

        # Tezinski prosjek; +eps da prazna predikcija ne dijeli nulom
        num = (bottleneck * attn).sum(dim=(2, 3))
        den = attn.sum(dim=(2, 3)).clamp(min=1e-4)
        lesion = num / den                                        # (B, C)
        return torch.cat([gap, lesion], dim=1)

    def _init_weights(self):
        """He inicijalizacija — standard za ReLU mreze."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.01)
                nn.init.zeros_(m.bias)

        # Izlazni 1x1 conv NE smije ici na kaiming.
        # kaiming(fan_out) racuna std = sqrt(2 / (out_ch * kh * kw)); ovdje je
        # out_ch=1 i kernel 1x1, pa fan_out = 1 i std ispadne 1.41. Sa 64
        # ulaznih kanala to daje pocetne logite reda +-30, tj. sigmoid je
        # zasicen na 0 ili 1 jos prije prve iteracije. Gradijent kroz
        # zasiceni sigmoid je prakticno nula, pa segmentacija dugo "stoji".
        # Mali init drzi pocetne logite oko nule (p ~ 0.5), odakle model
        # normalno krece.
        nn.init.normal_(self.outc.weight, 0.0, 0.01)
        nn.init.zeros_(self.outc.bias)

    def forward(self, x):
        # Encoder — cuvamo izlaz svakog nivoa kao skip konekciju
        skips = []
        x = self.inc(x)
        skips.append(x)
        for down in self.downs:
            x = down(x)
            skips.append(x)

        bottleneck = skips[-1]

        # Decoder — skipovi se troše unatrag (zadnji je bottleneck, preskace se)
        for i, up in enumerate(self.ups):
            x = up(x, skips[-(i + 2)])

        seg_logits = self.outc(x)                                # (B, C, H, W)

        # Klasifikacija POSLIJE decodera: kod cls_pool="mask" joj treba
        # predikcija segmentacije da zna gdje da gleda.
        feats = self._pool_features(bottleneck, seg_logits)
        cls_logits = self.classifier(feats).squeeze(1)           # (B,)
        return seg_logits, cls_logits

    @torch.no_grad()
    def predict(self, x, seg_threshold=0.5):
        """
        Inferenca sa vjerovatnocama umjesto logita.

        Vraca
        -----
        seg_prob : (B, 1, H, W) float [0,1]
        seg_mask : (B, 1, H, W) float {0,1}
        cls_prob : (B,)         float [0,1]  — vjerovatnoca da je MALIGNO
        """
        was_training = self.training
        self.eval()
        seg_logits, cls_logits = self.forward(x)
        seg_prob = torch.sigmoid(seg_logits)
        cls_prob = torch.sigmoid(cls_logits)
        if was_training:
            self.train()
        return seg_prob, (seg_prob > seg_threshold).float(), cls_prob

    def count_parameters(self):
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    def summary(self, input_size=256):
        """input_size: int (kvadrat), (H, W) ili "HxW" — vidi preprocessing.as_hw."""
        from preprocessing import as_hw
        in_h, in_w = as_hw(input_size)
        total, trainable = self.count_parameters()
        bn_h = in_h // (2 ** self.depth)
        bn_w = in_w // (2 ** self.depth)
        print(f"\n{'=' * 58}")
        print("  UNetSegCls — strogo UNet, segmentacija + klasifikacija")
        print(f"{'=' * 58}")
        print(f"  Ulazni kanali     : {self.in_channels}")
        print(f"  Segmentacijskih   : {self.n_classes}")
        print(f"  Base filters      : {self.base_filters}")
        print(f"  Dubina            : {self.depth}")
        print(f"  Upsample          : {'bilinear' if self.bilinear else 'ConvTranspose'}")
        print(f"  Bottleneck kanala : {self.bottleneck_ch}")
        print(f"  Klasifikacija     : {'maskom vodjen + globalni' if self.cls_pool == 'mask' else 'globalni prosjek'} pooling")
        print(f"  Bottleneck size   : {bn_h}x{bn_w}   (ulaz {in_h}x{in_w})")
        if in_h % (2 ** self.depth) or in_w % (2 ** self.depth):
            print(f"  [!] ulaz nije djeljiv sa {2 ** self.depth} — Up blokovi ce "
                  f"paddati, sto radi ali gubi poravnanje na rubu")
        print(f"  Parametri         : {total / 1e6:.2f}M  (trenabilnih {trainable / 1e6:.2f}M)")
        print(f"{'=' * 58}\n")


# ============================================================================
# UNet SA PRETRENIRANIM ENKODEROM (ResNet34, ImageNet)
# ============================================================================

class ResNetUNet(UNetSegCls):
    """
    UNet ciji je enkoder ImageNet-pretreniran ResNet34.

    I DALJE JE UNET: enkoder -> bottleneck -> dekoder sa skip konekcijama na
    svakom nivou. Razlika je samo u tome sto enkoder ne krece od nule.

    ZASTO
    -----
    Na 1592 mase enkoder od nule nema dovoljno podataka da nauci dobre
    detektore rubova i tekstura — izmjereno: train ~= val u svakom treningu,
    dakle model ne moze ni trening da nauci. ImageNet enkoder te filtere vec
    ima; treba ih samo fino podesiti na mamografiju. U literaturi je to
    tipicno +0.10-0.15 Dice na malim medicinskim datasetima, i to je jedini
    pojedinacni potez tog reda velicine koji je preostao.

    1-KANALNI ULAZ
    --------------
    ResNet ocekuje RGB. Umjesto da tripliramo grayscale (3x memorije ni za
    sta), prvi konv sloj se pretvara u 1-kanalni sabiranjem RGB tezina —
    standardan trik koji zadrzava sto je nauceno.

    NIVOI (ulaz H x W)
    ------------------
        conv1+bn+relu   64 kanala   H/2     skip
        maxpool+layer1  64          H/4     skip
        layer2          128         H/8     skip
        layer3          256         H/16    skip
        layer4          512         H/32    bottleneck
    Dekoder vraca H/32 -> H kroz 5 Up blokova; zadnji nema skip (ulaz je
    1-kanalna sirova slika, nema sta korisno da se spoji).

    DIFERENCIJALNI LR
    -----------------
    encoder_param_groups() vraca enkoder i ostalo odvojeno, da enkoder ide
    na ~10x manji LR. Visok LR bi u prvim epohama unistio pretrenirane
    tezine prije nego sto dekoder nauci ista.
    """

    # kanali po nivou: stem, layer1..layer4
    CHANNELS = {"resnet34": (64, 64, 128, 256, 512),
                "resnet50": (64, 256, 512, 1024, 2048)}

    def __init__(self, in_channels=1, n_classes=1, dropout=0.5,
                 cls_pool="avg", pretrained=True, bilinear=True, arch="resnet34"):
        # Namjerno NE zovemo UNetSegCls.__init__ — gradimo drugaciji enkoder.
        nn.Module.__init__(self)
        import torchvision.models as tvm
        if arch not in self.CHANNELS:
            raise ValueError(f"nepoznat enkoder {arch}")

        self.in_channels  = in_channels
        self.n_classes    = n_classes
        self.base_filters = 64
        self.depth        = 5
        self.bilinear     = bilinear
        self.cls_pool     = cls_pool
        self.encoder_name = arch + (" (ImageNet)" if pretrained else " (od nule)")

        # resnet50: V2 tezine (80.9% ImageNet top-1 naspram 76.1% za V1)
        weights = {"resnet34": "ResNet34_Weights.IMAGENET1K_V1",
                   "resnet50": "ResNet50_Weights.IMAGENET1K_V2"}[arch]
        r = getattr(tvm, arch)(weights=weights.split(".")[1] if pretrained else None)
        c0, c1, c2, c3, c4 = self.CHANNELS[arch]

        # --- 1-kanalni conv1: saberi RGB tezine ---------------------------
        if in_channels != 3:
            w = r.conv1.weight.data                          # (64, 3, 7, 7)
            conv1 = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
            if in_channels == 1:
                conv1.weight.data = w.sum(dim=1, keepdim=True)
            else:
                conv1.weight.data = w.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1)
            r.conv1 = conv1

        # --- ENKODER (ResNet) --------------------------------------------
        self.stem   = nn.Sequential(r.conv1, r.bn1, r.relu)   # c0 @ H/2
        self.pool   = r.maxpool
        self.layer1 = r.layer1                                 # c1 @ H/4
        self.layer2 = r.layer2                                 # c2 @ H/8
        self.layer3 = r.layer3                                 # c3 @ H/16
        self.layer4 = r.layer4                                 # c4 @ H/32
        self.bottleneck_ch = c4

        # --- DEKODER (isti Up blokovi kao vanilla UNet) ------------------
        # Up(in_ch = kanali_x + kanali_skipa, out_ch)
        # Dekoder je iste sirine za oba enkodera; mijenja se samo sta ulazi sa skipova
        self.up1 = Up(c4 + c3, 256, bilinear)                  # H/16
        self.up2 = Up(256 + c2, 128, bilinear)                 # H/8
        self.up3 = Up(128 + c1, 64,  bilinear)                 # H/4
        self.up4 = Up(64 + c0,  32,  bilinear)                 # H/2
        self.up5_conv = DoubleConv(32, 16)                     # H   (bez skipa)

        # --- SEGMENTACIJSKA GLAVA ---------------------------------------
        self.outc = nn.Conv2d(16, n_classes, kernel_size=1)

        # --- KLASIFIKACIJSKA GLAVA (ista kao kod vanilla UNet-a) ---------
        feat_ch = self.bottleneck_ch * (2 if cls_pool == "mask" else 1)
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(feat_ch),
            nn.Linear(feat_ch, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        # Init SAMO novih slojeva — enkoder je pretreniran i ne dira se
        for mod in [self.up1, self.up2, self.up3, self.up4, self.up5_conv,
                    self.classifier]:
            for m in mod.modules():
                if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0.0, 0.01); nn.init.zeros_(m.bias)
        nn.init.normal_(self.outc.weight, 0.0, 0.01)    # vidi komentar u UNetSegCls
        nn.init.zeros_(self.outc.bias)

    def encoder_parameters(self):
        for mod in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from mod.parameters()

    def decoder_parameters(self):
        enc = {id(p) for p in self.encoder_parameters()}
        return (p for p in self.parameters() if id(p) not in enc)

    def forward(self, x):
        s1 = self.stem(x)                     # 64  @ H/2
        s2 = self.layer1(self.pool(s1))       # 64  @ H/4
        s3 = self.layer2(s2)                  # 128 @ H/8
        s4 = self.layer3(s3)                  # 256 @ H/16
        bottleneck = self.layer4(s4)          # 512 @ H/32

        d = self.up1(bottleneck, s4)
        d = self.up2(d, s3)
        d = self.up3(d, s2)
        d = self.up4(d, s1)
        d = F.interpolate(d, scale_factor=2, mode="bilinear", align_corners=True)
        d = self.up5_conv(d)
        seg_logits = self.outc(d)

        feats = self._pool_features(bottleneck, seg_logits)
        cls_logits = self.classifier(feats).squeeze(1)
        return seg_logits, cls_logits

    def summary(self, input_size=256):
        from preprocessing import as_hw
        in_h, in_w = as_hw(input_size)
        total, trainable = self.count_parameters()
        enc = sum(p.numel() for p in self.encoder_parameters())
        print(f"\n{'=' * 58}")
        print("  ResNetUNet — UNet sa pretreniranim ResNet34 enkoderom")
        print(f"{'=' * 58}")
        print(f"  Enkoder           : {self.encoder_name}  ({enc / 1e6:.1f}M param)")
        print(f"  Ulazni kanali     : {self.in_channels}")
        print(f"  Bottleneck        : {self.bottleneck_ch} kanala @ {in_h // 32}x{in_w // 32}")
        print(f"  Klasifikacija     : {'maskom vodjen + globalni' if self.cls_pool == 'mask' else 'globalni prosjek'} pooling")
        if in_h % 32 or in_w % 32:
            print(f"  [!] ulaz nije djeljiv sa 32 — Up blokovi ce paddati")
        print(f"  Parametri         : {total / 1e6:.2f}M  (trenabilnih {trainable / 1e6:.2f}M)")
        print(f"{'=' * 58}\n")


def build_model(cfg, in_channels=1):
    """Kreira model iz TrainConfig objekta — koriste ga train.py i evaluate.py."""
    encoder = getattr(cfg, "encoder", "vanilla")
    if encoder in ResNetUNet.CHANNELS:
        return ResNetUNet(
            in_channels=in_channels, n_classes=1, dropout=cfg.dropout,
            cls_pool=getattr(cfg, "cls_pool", "avg"),
            pretrained=getattr(cfg, "pretrained", True), bilinear=cfg.bilinear,
            arch=encoder,
        )
    return UNetSegCls(
        in_channels=in_channels,
        n_classes=1,
        base_filters=cfg.base_filters,
        depth=cfg.depth,
        bilinear=cfg.bilinear,
        dropout=cfg.dropout,
        cls_pool=getattr(cfg, "cls_pool", "avg"),
    )


# ============================================================================
# SELF-TEST  ->  python unet.py
# ============================================================================

if __name__ == "__main__":
    from config import get_device

    device = get_device()

    for bf, bil in [(64, True), (32, True), (32, False)]:
        tag = f"base={bf} {'bilinear' if bil else 'convtranspose'}"
        model = UNetSegCls(in_channels=1, n_classes=1,
                           base_filters=bf, bilinear=bil).to(device)
        model.summary(input_size=256)

        x = torch.randn(2, 1, 256, 256, device=device)
        seg, cls = model(x)
        assert seg.shape == (2, 1, 256, 256), f"pogresan seg shape: {seg.shape}"
        assert cls.shape == (2,),             f"pogresan cls shape: {cls.shape}"
        print(f"[{tag}] 256x256 -> seg {tuple(seg.shape)}  cls {tuple(cls.shape)}  OK")

        # Backward — provjera da gradijenti teku kroz OBJE glave do encodera
        (seg.mean() + cls.mean()).backward()
        assert model.inc.block[0].weight.grad is not None, "nema gradijenta u encoderu"
        print(f"[{tag}] forward + backward OK")

        # LIDC nativna velicina
        seg2, _ = model(torch.randn(2, 1, 128, 128, device=device))
        assert seg2.shape == (2, 1, 128, 128)
        print(f"[{tag}] radi i na 128x128 (LIDC)  OK\n")

        del model, seg, cls, seg2
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("=== SVI TESTOVI MODELA PROSLI ===")
