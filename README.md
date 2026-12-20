# Web aplikacija — mamografija i CT pluća

Istraživački alat uz magistarski rad: dvofazni ResNet34-UNet ocrtava **mase i kalcifikacije na
mamografiji** i daje skor malignosti po dojci, a 3D detektor traži **nodule na CT-u pluća** (cijela
serija ili jedan presjek kao PNG) i procjenjuje malignost pronađenih nodula.

> Nije dijagnoza. Modeli su validirani samo na CBIS-DDSM (skenirani film) i LIDC-IDRI; na drugim
> uređajima i protokolima tačnost nije mjerena. Pragovi su sa validacije, vjerovatnoće nisu kalibrisane.

Ovo je samostalna kopija aplikacije iz projekta `AjnaTest/Unet-2-vrste-raka-2025` — isti kod obrade
(`clinical_predict*.py`), samo preuređene putanje, da se može klonirati i pokrenuti na drugom računaru.

---

## Pokretanje na Macu

Treba: **Python 3.11 ili 3.12**, **git**, i **GitHub CLI** (`gh`) jer je repo privatan pa se modeli
preuzimaju prijavljeni.

```bash
brew install python@3.12 git gh
gh auth login                      # jednom, GitHub nalog
git clone https://github.com/<korisnik>/<repo>.git
cd <repo>
python3 preuzmi_modele.py          # modeli (~1,4 GB) + demo snimci (~274 MB)
./pokreni.command                  # napravi .venv, instalira pakete, digne server
```

`pokreni.command` se može i dvokliknuti u Finderu. Otvara se <http://127.0.0.1:5000>.
Prvo pokretanje pravi `.venv` i instalira pakete (par minuta); svako sljedeće kreće odmah.

Ako Mac traži potvrdu za `pokreni.command` (nepoznat razvijač), u Terminalu:

```bash
chmod +x pokreni.command && ./pokreni.command
```

### Ručno, bez skripte

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
export TORCH_HOME="$PWD/.torch"
./.venv/bin/python -B backend/api_server.py --port 5000
```

---

## Koliko traje (CPU)

Aplikacija radi na CPU. Na Apple Silicon je otprilike kao na testiranom Windows laptopu, na starijem
Intel Macu sporije.

| Analiza | Trajanje |
|---|---|
| Jedan presjek pluća (PNG) | 5–10 s |
| CT serija (117–133 presjeka) | 3–4 min |
| Mamografija, dvije projekcije, mase + kalcifikacije | 3–4 min |

Ekran čekanja pokazuje napredak; analiza se radi kao posao u pozadini pa osvježavanje stranice
ne prekida obradu.

MPS (Appleov GPU) se **ne** koristi: pragovi su provjereni na CPU i CUDA, na MPS-u nisu mjereni.

---

## Demo primjeri

`demo/` ima po dva primjera za svaki ulaz — benigni i maligni, odabrani iz **testnih** skupova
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
| `demo/pluca/presjek_MALIGNO_LIDC-IDRI-0120_z149.png` | jedan presjek | Pluća → Jedan presjek |
| `demo/pluca/presjek_benigno_LIDC-IDRI-0092_z212.png` | isto, benigno | isto |

Velike snimke (DICOM mamografije i CT zip-ovi) ne stoje u gitu nego među prilozima uz izdanje;
`preuzmi_modele.py` ih spusti na mjesto. PNG presjeci su mali pa su u repou.

---

## Šta je gdje

```
backend/api_server.py      Flask: /api/health, /api/modeli, /api/dojka, /api/ct,
                           /api/pluca-presjek, /api/poslovi/<vrsta>
backend/cbis/              kod za mamografiju (CBIS-DDSM): clinical_predict.py, unet.py, stage2*…
backend/lidc/              kod za pluća (LIDC-IDRI): clinical_predict_ct.py, clinical_predict_png.py…
frontend/                  React + Vite izvor; frontend/dist je već izgrađen i server ga poslužuje
runs/                      modeli za dojku (faza 1 i 2) + clinical_config.json sa pragovima
backend/lidc/runs/         modeli za pluća + eval JSON-i sa radnim tačkama
demo/                      primjeri i izmjereni izlazi
modeli.json                spisak priloga uz izdanje: odredište, veličina, sha256
preuzmi_modele.py          preuzima priloge kroz `gh` i provjerava sha256
pokreni.command            pravi .venv, provjerava modele, diže server
```

Pragovi i izmjerene vrijednosti se **čitaju iz JSON-a uz modele**, nisu prepisani u kod — zato su
`clinical_config.json`, `eval_test.json`, `ceiling_val.json`, `sazetak_v5.json` i `kombinacija_ct_v5.json`
u gitu, a samo `.pth` fajlovi dolaze iz priloga.

### Promjena frontenda

```bash
cd frontend && npm install && npm run dev      # razvojni server na :5173, API na :5000
npm run build                                   # osvježi frontend/dist koji server poslužuje
```

---

## Modeli

`preuzmi_modele.py` povlači 14 fajlova (~1,4 GB) iz priloga uz izdanje `modeli-v1` ovog repoa i
provjerava sha256 svakog. Već preuzeti se preskaču, pa se prekinuto preuzimanje nastavlja.

| Sistem | Model |
|---|---|
| Mamografija, mase | faza 1 `patch_mass_cosema` → faza 2 `stage2_mass_v2` |
| Mamografija, kalcifikacije | faza 1 `patch_calc` → faza 2 `stage2_calc_v4_40ep` |
| CT pluća | detektor `det3d_v3` + faza 2 `fpr3d_u48/u32/u32s3` (`fpr_union`) |
| CT, malignost | `malig3d` + `malig2d/ct_v4` (kombinacija v5) |
| Presjek pluća (PNG) | `png_det/det_best` + `png_det2/fpr_best`, malignost `malig2d/png_v4` |

Uz njih ide i ImageNet ResNet34 iz torchvision keša (`.torch/`), da prvo pokretanje radi bez interneta.

**Režim „Blago osjetljivi" za mase nije u ovom paketu** — traži još četiri modela (oko 1 GB) i na CPU
je oko 2 min sporiji po snimku. Aplikacija to vidi preko `/api/health` i ne nudi ga; sve ostalo radi.

### Provjera bez preuzimanja

```bash
python3 preuzmi_modele.py --provjeri        # ispiše šta nedostaje
curl -s http://127.0.0.1:5000/api/health    # koji su sistemi spremni
```
