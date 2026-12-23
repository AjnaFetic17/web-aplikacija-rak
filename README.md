# Web aplikacija — mamografija i CT pluća

Istraživački alat uz magistarski rad: dvofazni ResNet34-UNet ocrtava **mase i kalcifikacije na
mamografiji** i daje skor malignosti po dojci, a 3D detektor traži **nodule na CT-u pluća** (cijela
serija ili jedan presjek kao PNG) i procjenjuje malignost pronađenih nodula.

> Nije dijagnoza. Modeli su validirani samo na CBIS-DDSM (skenirani film) i LIDC-IDRI; na drugim
> uređajima i protokolima tačnost nije mjerena. Pragovi su sa validacije, vjerovatnoće nisu kalibrisane.

Repo sadrži samo ono što aplikaciji treba za rad: kod obrade koji se pri analizi stvarno izvršava
(`clinical_predict*.py` i moduli koje oni uvoze), server, interfejs i primjere. Kod za pripremu
podataka, trening i evaluaciju nije ovdje.

---

## Pokretanje

Repo je **javan**: za kloniranje i preuzimanje modela ne treba GitHub nalog. Modeli (`.pth`) nisu
u gitu nego u prilozima uz izdanja repoa; skripta za pokretanje ih sama preuzme i provjeri (sha256)
pri prvom pokretanju.

Oba sistema rade isto: **prvo pokretanje** napravi okruženje `.venv` i instalira pakete (par minuta,
~1 GB), preuzme osnovne modele (~1,4 GB), kombinovani model (~0,2 GB) i modele za blago osjetljivi režim (~1,6 GB), digne server i otvori <http://127.0.0.1:5050> čim server
odgovori. **Svako sljedeće** pokretanje kreće za nekoliko sekundi. Server se gasi sa `Ctrl+C` u
prozoru u kojem radi.

| | Windows 10/11 | macOS |
|---|---|---|
| Pokretanje | `pokreni.bat` (dvoklik ili iz terminala) | `./pokreni.command` (ili dvoklik u Finderu) |
| Python | 3.11 ili 3.12, ili `uv` (donosi svoj 3.12) | isto; preporuka `uv` |
| Uređaj za analizu | CPU | Apple GPU (MPS) ako prođe probu, inače CPU |

> **Python 3.13 ne radi** sa ovim verzijama paketa (nema gotovih paketa za `scipy`/`numpy`, pip bi
> ih gradio iz izvora i pao). Obje skripte zato same biraju 3.12 ili 3.11 i postojeći `.venv` na
> drugoj verziji naprave ponovo. Najjednostavnije je instalirati **`uv`**: tada sistemski Python
> uopšte nije bitan.

### Windows

U PowerShellu (jednom):

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
```

Zatvoriti i ponovo otvoriti PowerShell (da vidi nove programe), pa:

```powershell
git clone https://github.com/AjnaFetic17/web-aplikacija-rak.git
cd web-aplikacija-rak
.\pokreni.bat
```

Bez `uv`-a `pokreni.bat` traži Python 3.12/3.11 preko `py` launchera (`winget install Python.Python.3.12`).
Drugi port: `$env:PORT=5051; .\pokreni.bat`.

### macOS

U Terminalu (jednom; treba [Homebrew](https://brew.sh)):

```bash
brew install uv git
git clone https://github.com/AjnaFetic17/web-aplikacija-rak.git
cd web-aplikacija-rak
./pokreni.command
```

Ako Mac ne da pokrenuti skriptu (nepoznat razvijač): `chmod +x pokreni.command && ./pokreni.command`.

> Port je **5050**, ne 5000: na Macu port 5000 drži AirPlay Receiver i vraća
> „Access to 127.0.0.1 was denied — HTTP ERROR 403". Drugi port: `PORT=5051 ./pokreni.command`.

> brew Python na nekim Macovima ima pokvaren XML modul (`pyexpat`): tada `platform.mac_ver()` vraća
> prazno i pip puca već pri pravljenju `.venv`-a (`ValueError: invalid literal for int()` u
> `truststore/_macos.py`). Skripta to provjeri unaprijed i kaže `brew install uv` umjesto da padne
> usred instalacije.

### Režim „Blago osjetljivi" (nije obavezan)

Treba još ~1,6 GB modela. `pokreni.bat` / `pokreni.command` ih same preuzmu; ručno, kad okruženje već postoji:

```powershell
.\.venv\Scripts\python preuzmi_modele.py --sta osjetljivi      # Windows
```

```bash
./.venv/bin/python preuzmi_modele.py --sta osjetljivi            # macOS
```

Bez njih aplikacija radi normalno; opcija „Blago osjetljivi“ se tada vidi posivljena, uz razlog.

### Kombinovani model (MIX v4)

U koraku „Postavke“ polje **Model** nudi *Posebni (usvojeni)* i *Kombinovani (MIX v4)*. Kombinovani
je jedan ResNet34-UNet za dojku i pluća. U radu **nije usvojen**, jer hipoteza H4 nije prihvaćena:
na CBIS testu promašuje više masa (29,7 % naspram 17,6 %, sistem sa fazom 2), a na pronađenim CT
nodulima procjena malignosti ima AUC 0,845 naspram 0,907 posebnih modela. U aplikaciji je zato
samo za poređenje; podrazumijevani su posebni modeli, a izvještaj kombinovanog modela nosi to
upozorenje.

| Ulaz | Šta radi kombinovani model |
|---|---|
| Mamografija | faza 1 za mase je MIX v4, faza 2 ista (v2); pragovi sa validacije (`runs/mix_v4/klinika_mase/clinical_config.json`). Kalcifikacije idu iz posebnog modela, jer MIX nije učio na njima. Blago osjetljivi režim mase postoji samo uz posebni model. |
| CT serija | detekcija je ista (3D sistem); malignost pronađenih nodula daje MIX v4 (isječak 162 px, 5 presjeka, 3 kanala), pragovi sa validacije (`ct_test_mix4.json`). |
| PNG presjek | ne nudi se: MIX v4 nije evaluiran na PNG presjeku (server vraća 501). |

Obrada je ista kao u evaluaciji MIX v4: za mase je provjerena na 20 test snimaka
(`check_breast_equivalence_kombinirani`), a za CT na nalazima iz evaluacije
(`clinical_predict_ct.mix_logit` prema `lidc_full_crops.det_logits`).

### Ručno, bez skripte

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv -r requirements.txt
python preuzmi_modele.py --sta modeli
export TORCH_HOME="$PWD/.torch"               # Windows: $env:TORCH_HOME="$PWD\.torch"
.venv/bin/python -B backend/api_server.py --port 5050 --device auto   # Windows: .venv\Scripts\python
```

---

## Uređaj i trajanje

Server sam bira uređaj (`--device auto`): CUDA ako postoji, zatim **Apple GPU (MPS)** ako kratka
proba sa 2D i 3D konvolucijom prođe, inače CPU. Koji je izabran piše u prozoru servera
(`== uredjaj za analizu: …`), u gornjem desnom uglu aplikacije i u izvještaju (`uredjaj`).

- Ako neka analiza na MPS-u pukne, server je **ponovi na CPU** i do kraja rada ostaje na CPU, pa
  korisnik dobije rezultat u svakom slučaju.
- Pragovi su određeni i provjereni na CPU i CUDA. Na MPS-u se brojevi mogu razlikovati u zadnjim
  decimalama, pa granični slučaj (skor tik uz prag) može ispasti drugačije. Za tačno ponašanje kao
  u radu: `UREDJAJ=cpu ./pokreni.command` (Windows: `$env:UREDJAJ="cpu"; .\pokreni.bat`).
- 3D konvolucije su na CPU Apple Silicon Maca višestruko sporije nego na x86 CPU: ista CT serija
  koja na Windows laptopu traje nekoliko minuta trajala je na MacBook Airu (CPU) više od 30 minuta.
  Zato je na Macu podrazumijevani uređaj Apple GPU.

Izmjereno na Windows laptopu, CPU (10 niti). „≤ 3,9 GB" je najveći vrh od tri posla poslana zajedno (PNG, dojka, CT 0747); CT 0337 je mjeren sam.

| Analiza | Trajanje | Vrh RAM-a (proces analize) |
|---|---|---|
| Jedan presjek pluća (PNG) | ~6 s (sa učitavanjem modela) | nije zasebno mjereno |
| CT serija (133 presjeka, demo 0747) | ~3,5 min | ≤ 3,9 GB |
| CT serija (117 presjeka, demo 0337) | ~4,3 min | ~4,0 GB |
| Mamografija, CC + MLO, mase | ~2 min | ≤ 3,9 GB |

Svaka analiza radi u **zasebnom procesu** koji se ugasi kad završi, pa operativni sistem vrati svu
memoriju: server između analiza drži ~0,3 GB. (Dok je sve radilo u procesu servera, server je
poslije jednog CT-a i jedne dojke trajno držao ~4,7 GB, jer alokator ne vraća oslobođenu memoriju —
na Macu sa 8 GB to je značilo swap i analize od pola sata.) Modeli se zato učitavaju pri svakoj
analizi; to traje nekoliko sekundi. Za računar sa mnogo RAM-a: `--bez-procesa` drži modele učitane.
Za CT treba **bar 8 GB RAM-a**, uz što manje drugih otvorenih programa.

Analize idu jedna po jedna. Posao koji čeka je „u redu" (vidi se koliko ih je ispred), a sat mu
krene tek kad stvarno počne. Analiza radi kao posao u pozadini: promjena taba, osvježavanje ili
zatvaranje stranice je ne prekidaju, a otvorena stranica pokupi rezultat (server ga čuva sat vremena).

---

## Demo primjeri

`demo/` ima benigne i maligne primjere za svaki ulaz, odabrani iz **testnih** skupova
(nikad viđeni u treningu). Svi su propušteni kroz ovu aplikaciju i izmjereni izlazi su u
[demo/README.md](demo/README.md), zajedno sa preporukom koji režim koristiti na odbrani.

| Fajl | Šta je | Gdje se učitava |
|---|---|---|
| `demo/dojka/01_mase_MALIGNO_P_00066_lijeva/*.dcm` | mamografija, masa, maligno | Mamografija → Snimci |
| `demo/dojka/02_mase_benigno_P_00433_lijeva/*.dcm` | mamografija, masa, benigno | isto |
| `demo/dojka/03_kalcifikacije_MALIGNO_P_01390_desna/*.dcm` | kalcifikacije, maligno | isto |
| `demo/dojka/04_kalcifikacije_benigno_P_01882_lijeva/*.dcm` | kalcifikacije, benigno | isto |
| `demo/pluca/ct_serija_MALIGNO_LIDC-IDRI-0337.zip` | CT serija, 117 presjeka | Pluća → Cijela CT serija |
| `demo/pluca/ct_serija_benigno_LIDC-IDRI-0747.zip` | CT serija, 133 presjeka | isto |
| `demo/pluca/presjeci/01…05_MALIGNO_*.png` | jedan presjek, maligna nodula 16–31 mm | Pluća → Jedan presjek |
| `demo/pluca/presjeci/06…10_benigno_*.png` | jedan presjek, benigna nodula 6–11 mm | isto |

Svi primjeri su **u repou**, pa dolaze sa klonom i ne treba ih posebno preuzimati — zato klon
zauzima oko 400 MB (274 MB snimaka u radnom stablu plus git historija). Najveći fajl je 38 MB.

---

## Šta je gdje

```
backend/api_server.py      Flask: /api/health, /api/modeli, /api/dojka, /api/ct,
                           /api/pluca-presjek, /api/poslovi/<vrsta>
backend/cbis/              obrada mamografije: clinical_predict.py i moduli koje uvozi
backend/lidc/              obrada CT-a i presjeka: clinical_predict_ct.py, clinical_predict_png.py i moduli koje uvoze
frontend/                  React + Vite izvor; frontend/dist je već izgrađen i server ga poslužuje
runs/                      modeli za dojku (faza 1 i 2) + clinical_config.json sa pragovima
backend/lidc/runs/         modeli za pluća + eval JSON-i sa radnim tačkama
demo/                      primjeri i izmjereni izlazi
modeli.json                spisak priloga uz izdanje: odredište, veličina, sha256
preuzmi_modele.py          preuzima priloge (HTTPS ili `gh`) i provjerava sha256
pokreni.command            macOS: pravi .venv, preuzme/provjeri modele, diže server
pokreni.bat                Windows: isto
```

Pragovi i izmjerene vrijednosti se **čitaju iz JSON-a uz modele**, nisu prepisani u kod — zato su
`clinical_config.json`, `eval_test.json`, `ceiling_val.json`, `sazetak_v5.json` i `kombinacija_ct_v5.json`
u gitu, a samo `.pth` fajlovi dolaze iz priloga.

### Promjena frontenda

```bash
cd frontend && npm install && npm run dev      # razvojni server na :5173, API na :5050
npm run build                                   # osvježi frontend/dist koji server poslužuje
```

---

## Modeli

`preuzmi_modele.py` povlači priloge uz izdanja ovog repoa i provjerava sha256 svakog. Već preuzeti
se preskaču, pa se prekinuto preuzimanje nastavlja.

| Grupa | Izdanje | Veličina | Čemu služi |
|---|---|---|---|
| `--sta modeli` | `modeli-v1` | ~1,4 GB | bez ovoga aplikacija ne radi |
| `--sta osjetljivi` | `modeli-v2` | ~1,6 GB | režim „Blago osjetljivi" za mase |
| `--sta kombinirani` | `modeli-v3` | ~0,2 GB | kombinovani model MIX v4 (poređenje) |

Bez argumenta skripta povlači sve tri grupe (~3,2 GB). Demo snimci nisu među prilozima — oni su u repou.

| Sistem | Model |
|---|---|
| Mamografija, mase | faza 1 `patch_mass_cosema` → faza 2 `stage2_mass_v2` |
| Mamografija, kalcifikacije | faza 1 `patch_calc` → faza 2 `stage2_calc_v4_40ep` |
| CT pluća | detektor `det3d_v3` + faza 2 `fpr3d_u48/u32/u32s3` (`fpr_union`) |
| CT, malignost | `malig3d` + `malig2d/ct_v4` (kombinacija v5) |
| Presjek pluća (PNG) | `png_det/det_best` + `png_det2/fpr_best`, malignost `malig2d/png_v4` |
| Kombinovani (nije usvojen) | `mix_v4` — mamografija (`runs/mix_v4/best_model.pth`) i CT (`backend/lidc/runs/mix_v4/best.pth`) |
| Mamografija, mase — blago osjetljivi | + `patch_mass_neg`, `patch_mass_r34_c`, `patch_mass_r50b`, `candcls/cls_v2_best` |

Uz njih ide i ImageNet ResNet34 iz torchvision keša (`.torch/`), da prvo pokretanje radi bez interneta.

### Režim „Blago osjetljivi" za mase

Uz standardne modele faze 1 koriste se još tri (`patch_mass_neg`, `patch_mass_r34_c`,
`patch_mass_r50b`); njihova maksimalna mapa daje dodatne kandidate, a klasifikator kandidata
(`candcls/cls_v2_best`) propušta do dva koja nisu u okviru standardnog kandidata. Na CBIS testu
**83,7 % pronađenih masa i Dice 0,515**, naspram 82,4 % / 0,527 u standardnom režimu.

Košta ~1,6 GB i oko 2 min više po snimku na CPU, a granični kandidati mogu ispasti drugačije nego na
GPU, gdje je režim provjeren. Zato je u zasebnoj grupi: ako ta četiri fajla nisu preuzeta, aplikacija
to vidi preko `/api/health` i režim ne nudi — sve ostalo radi normalno.

### Provjera bez preuzimanja

```bash
python3 preuzmi_modele.py --provjeri                  # ispiše šta nedostaje
python3 preuzmi_modele.py --sta osjetljivi --provjeri # samo za osjetljivi režim
curl -s http://127.0.0.1:5050/api/health    # koji su sistemi spremni
```
