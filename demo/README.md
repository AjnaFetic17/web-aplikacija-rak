# Demo primjeri za web aplikaciju

Primjeri za prikaz aplikacije: dojka i pluća, benigno i maligno.
Svi su iz **testnog skupa** — nijedan nije korišten za treniranje ni za biranje pragova.

Svaki primjer je **stvarno propušten kroz aplikaciju** (CPU; dojka i CT 18. 12. 2026., presjeci
21. 12. 2026.), a izmjereni nalazi su u tabelama ispod.

Fajlovi se dodaju u koraku „Snimci“, prevlačenjem ili klikom na polje za dodavanje.

---

## Dojka — mamografija (`dojka/`)

Dodaj **oba snimka iz jednog foldera** (CC i MLO iste strane). Jedna analiza je za jednu
pacijentkinju: snimke iz dva foldera aplikacija ne prima zajedno. Analiza traje oko **4 minute**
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

### Jedan presjek (.png, folder `pluca/presjeci/`), režim „standardna“

Deset presjeka, pet malignih i pet benignih nodula, poredani po veličini. Na svakom je nodula
jasno vidljiva. „Ocjene“ su ocjene malignosti radiologa LIDC-IDRI-ja (1 = vrlo vjerovatno benigno,
5 = vrlo vjerovatno maligno); promjer je iz anotacije, jer ga aplikacija iz PNG-a ne može izmjeriti.

| fajl | promjer | ocjene | oznaka | najveći skor malignosti | šta aplikacija kaže |
|---|---|---|---|---|---|
| `01_MALIGNO_31mm_LIDC-IDRI-0221_z103.png` | 30,6 mm | 4 5 5 5 | 3 | 0,960 | **sumnjivo** ✔ |
| `02_MALIGNO_20mm_LIDC-IDRI-0337_z56.png` | 20,3 mm | 5 5 5 4 | 2 | 0,845 | **sumnjivo** ✔ |
| `03_MALIGNO_17mm_LIDC-IDRI-0925_z173.png` | 17,1 mm | 5 4 5 4 | 3 | 0,767 | **sumnjivo** ✔ |
| `04_MALIGNO_17mm_LIDC-IDRI-0120_z149.png` | 16,9 mm | 4 4 4 | 1 | 0,941 | **sumnjivo** ✔ |
| `05_MALIGNO_16mm_LIDC-IDRI-0913_z320.png` | 15,5 mm | 4 5 5 | 2 | 0,619 | **sumnjivo** ✔ |
| `06_benigno_11mm_LIDC-IDRI-0749_z33.png` | 11,4 mm | 1 1 1 1 | 3 | 0,185 | nije sumnjivo ✔ |
| `07_benigno_9mm_LIDC-IDRI-0801_z264.png` | 8,7 mm | 1 1 1 1 | 2 | 0,034 | nije sumnjivo ✔ |
| `08_benigno_8mm_LIDC-IDRI-0118_z142.png` | 7,8 mm | 1 1 1 | 1 | 0,112 | nije sumnjivo ✔ |
| `09_benigno_7mm_LIDC-IDRI-0861_z51.png` | 7,2 mm | 1 1 1 1 | 1 | 0,043 | nije sumnjivo ✔ |
| `10_benigno_6mm_LIDC-IDRI-0523_z128.png` | 6,5 mm | 1 1 1 1 | 1 | 0,272 | nije sumnjivo ✔ |

Sve oznake su na samoj noduli, nijedna drugdje na presjeku. Kod većih nodula aplikacija stavi
**više oznaka na istu nodulu** (2–3). To nije više nalaza, nego jedan nalaz koji je detektor
pogodio na više mjesta.

Trajanje: nekoliko sekundi po presjeku. Presjeci su u standardnom plućnom prozoru (W 1500, L −600),
512 × 512, 8 bita, isto kao presjeci na kojima je sistem za PNG evaluiran. Na jednom presjeku
nema Hounsfieldovih jedinica ni susjednih presjeka, pa se promjer ne procjenjuje.

---

## Kako su primjeri izabrani

- **Dojka.** Iz testnog skupa uzeti su parovi CC + MLO iste strane kod kojih je površina lezije
  blizu **medijane** svoje grupe, da primjer ne bude ni najlakši ni najteži slučaj. Nalazi u
  tabeli su ono što je izašlo iz aplikacije, bez ponovnog biranja.
- **Pluća, CT serije.** Izabrani su testni skenovi na kojima su ocjene radiologa jednoznačne (svi
  4–5 za maligno, odnosno 1 za benigno) i na kojima detektor u standardnom režimu, prema sačuvanoj
  evaluaciji, ne prijavljuje lažne nalaze. Cilj je čist primjer.
- **Pluća, presjeci.** Kandidati su unaprijed određeni prema anotacijama, prije pokretanja
  aplikacije: sve nodule iz testnog skupa koje su ocijenila bar 3 radiologa, i to jednoglasno
  (svi ≥ 4 za maligno, svi ≤ 2 i promjer ≥ 6,5 mm za benigno). Uzet je presjek kroz centar
  nodule. Takvih je 30; svi su propušteni kroz aplikaciju. Aplikacija je tačno odgovorila na
  23 od 30, i od tih 23 izabrano je deset s najjasnijim prikazom. Sedam promašaja: nodula nije
  nađena (1 maligna, 4 benigne), maligna je nađena, ali sa skorom ispod praga (1), ili je benigna
  dobila skor iznad praga (1). Promašaji se namjerno
  ne prikazuju, pa ovih deset **ne govori ništa o tačnosti**.

Ovo su **primjeri, ne mjera tačnosti**. Mjereni rezultati na cijelom testnom skupu su u radu i
u samoj aplikaciji (CBIS test: mase 82,4 % pronađenih, Dice 0,527, AUC po dojci 0,859;
LIDC test: 82 % nodula uz 1 lažni nalaz po skenu).

## Napomena o CT fajlovima

Dvije `.zip` serije su ponovo napisane iz sačuvanog HU volumena pripreme, jer originalni DICOM
fajlovi više nisu bili na disku. Vrijednosti piksela (Hounsfieldove jedinice) i geometrija
(veličina piksela, razmak presjeka) su iste, a zaglavlja su minimalna. Provjereno je da aplikacija
iz ovih `.zip` fajlova dobije identičan volumen: isti oblik i razmak, a razlika je 0 HU.

## Ograničenja koja treba reći uz demo

- Sistem je validiran samo na CBIS-DDSM-u (skenirani film) i LIDC-IDRI-ju. Na drugim uređajima
  tačnost nije mjerena.
- Skor malignosti nije vjerovatnoća maligniteta pacijentkinje. Kod CT-a je procjena malignosti
  ocjena radiologa, ne patohistologija.
- Rezultat nije klinička dijagnoza i ne zamjenjuje radiologa.
