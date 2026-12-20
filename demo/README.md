# Demo primjeri za web aplikaciju

Osam primjera za prikaz aplikacije: dojka i pluća, benigno i maligno.
Svi su iz **testnog skupa** — nijedan nije korišten za treniranje ni za biranje pragova.

Svaki primjer je **stvarno propušten kroz aplikaciju** (CPU, 18. 12. 2026.); izmjereni nalazi su
u tabelama ispod, a puni izvještaji u `rezultati/`.

Fajlovi se dodaju u koraku „Snimci“, prevlačenjem ili klikom na polje za dodavanje.

---

## Dojka — mamografija (`dojka/`)

Dodaj **oba snimka iz jednog foldera** (CC i MLO iste strane). Analiza traje oko **4 minute**
po paru na procesoru.

> **Za demo koristi režim „balansiran“.** U njemu sva četiri primjera ispadnu tačno.
> Skrining režim je namjerno preosjetljiv (prag je postavljen na 90 % osjetljivosti, pa je
> specifičnost niska) i na benignim primjerima javlja lažnu uzbunu — to je kompromis koji
> režim bira, i dobra je stvar za pokazati, ali ne kao prvi utisak.

| folder | nalaz po CBIS-DDSM-u | **balansiran** — šta aplikacija kaže | skrining |
|---|---|---|---|
| `01_mase_MALIGNO_P_00066_lijeva` | masa, **maligna** | mase 0,971 ≥ 0,747 → **sumnjivo** ✔ | sumnjivo ✔ |
| `02_mase_benigno_P_00433_lijeva` | masa, benigna | mase 0,061 → bez sumnjivog nalaza ✔ | bez sumnjivog ✔ |
| `03_kalcifikacije_MALIGNO_P_01390_desna` | kalcifikacije, **maligne** | kalc. 0,951 ≥ 0,445 → **sumnjivo** ✔ | sumnjivo ✔ |
| `04_kalcifikacije_benigno_P_01882_lijeva` | kalcifikacije, benigne | kalc. 0,438 < 0,445 → bez sumnjivog ✔ | lažna uzbuna ✘ |

Dvije napomene, da ne iznenade na odbrani:

- Aplikacija gleda **obje vrste lezije** na svakom snimku. Kod primjera 01 (maligna masa) i
  kanal za kalcifikacije pređe prag (0,876). Ako želiš čist prikaz jedne vrste, u koraku
  „Postavke“ ostavi samo tu vrstu lezije.
- Kod primjera 04 skor 0,438 je tik ispod praga 0,445. Tačno je, ali za dlaku — nije primjer
  za tvrdnju da sistem benigne slučajeve prepoznaje sigurno.

Snimci su originalni DICOM fajlovi iz CBIS-DDSM-a (skenirani film), 19–28 MB po snimku.

## Pluća — CT (`pluca/`)

### Cijela serija (.zip), režim „standardna“

| fajl | sken | po LIDC-IDRI-u | šta aplikacija kaže |
|---|---|---|---|
| `ct_serija_MALIGNO_LIDC-IDRI-0337.zip` | 117 presjeka, 38 MB | 2 nodule, 20,3 i 36,6 mm, sva 4 radiologa ocjena 5 | 255 kandidata → **2 nodule**, obje **sumnjivo maligne** (0,726 i 0,846), nijedan lažni nalaz ✔ |
| `ct_serija_benigno_LIDC-IDRI-0747.zip` | 133 presjeka, 38 MB | 1 nodula, 6,8 mm, ocjena radiologa 1 | 199 kandidata → **1 nodula**, skor malignosti 0,327 → **nije sumnjiva** ✔ |

Trajanje: 246 s i 196 s na procesoru (oko 4 minute).

### Jedan presjek (.png), režim „standardna“

| fajl | po LIDC-IDRI-u | šta aplikacija kaže |
|---|---|---|
| `presjek_MALIGNO_LIDC-IDRI-0120_z149.png` | nodula 16,9 mm, sva 3 radiologa ocjena 4 | **1 nalaz**, skor malignosti 0,941 → **sumnjivo** ✔ |
| `presjek_benigno_LIDC-IDRI-0092_z212.png` | nodula 6,0 mm, sva 3 radiologa ocjena 1 | **1 nalaz**, skor malignosti 0,440 → **nije sumnjivo** ✔ |

Trajanje: 10 s i 5 s. Presjek je u standardnom plućnom prozoru (W 1500, L −600), 512 × 512,
8 bita — isto kao presjeci na kojima je sistem za PNG evaluiran. Na jednom presjeku nema
Hounsfieldovih jedinica ni susjednih presjeka, pa se promjer ne procjenjuje.

---

## Kako su primjeri izabrani

- **Dojka.** Iz testnog skupa uzeti su parovi CC + MLO iste strane kod kojih je površina lezije
  blizu **medijane** svoje grupe, da primjer ne bude ni najlakši ni najteži slučaj. Nalazi u
  tabeli su ono što je izašlo iz aplikacije, bez ponovnog biranja.
- **Pluća.** Izabrani su testni skenovi na kojima su ocjene radiologa jednoznačne (svi 4–5 za
  maligno, odnosno 1 za benigno) i na kojima detektor u standardnom režimu, prema sačuvanoj
  evaluaciji, ne prijavljuje lažne nalaze — da se vidi čist primjer.

Ovo su **primjeri, ne mjera tačnosti**. Mjereni rezultati na cijelom testnom skupu su u radu i
u samoj aplikaciji (CBIS test: mase 82,4 % pronađenih, Dice 0,527, AUC po dojci 0,859;
LIDC test: 82 % nodula uz 1 lažni nalaz po skenu).

## Napomena o CT fajlovima

Originalni LIDC-IDRI DICOM fajlovi više nisu na disku (obrisani zbog prostora). Dvije `.zip`
serije su **ponovo napisane** iz sačuvanog volumena pripreme (`D:/Ajna/LIDC_Full2026/vol`):
vrijednosti piksela u Hounsfieldovim jedinicama i geometrija (veličina piksela, razmak
presjeka) su iste, a zaglavlja su minimalna i sintetska. Provjereno: kad aplikacija učita ovaj
`.zip`, dobije **identičan volumen** kao priprema — isti oblik, isti razmak, najveća razlika
0 HU. Skripte i provjera: `rezultati/kako_su_napravljeni.md`.

## Ograničenja koja treba reći uz demo

- Sistem je validiran samo na CBIS-DDSM-u (skenirani film) i LIDC-IDRI-ju. Na drugim uređajima
  tačnost nije mjerena.
- Skor malignosti nije vjerovatnoća maligniteta pacijentkinje. Kod CT-a je procjena malignosti
  ocjena radiologa, ne patohistologija.
- Rezultat nije klinička dijagnoza i ne zamjenjuje radiologa.
