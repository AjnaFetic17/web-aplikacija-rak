# Frontend (React + Vite)

Prednji dio za `WebApp2026/api_server.py`. Komponente su iz dizajn sistema „Ajna Fetić“.

**Raspored (od 17. 12. 2026.): čarobnjak u tri koraka** — `1 Snimci → 2 Postavke → 3 Rezultat`.
U jednom trenutku vidi se jedan korak, u jednoj koloni; na prethodni korak se vraća klikom na
traku koraka ili dugmetom „Nazad“. Dok analiza radi, koraci su zaključani.
Boje: podloga je neutralna i tamna (snimak je najsvjetlije na ekranu), a ljubičasta (pluća) i
roza (dojka) koriste se samo kao akcent — dugme, kontura, aktivni korak, zaključak.

## Pokretanje

    npm install          # jednom: React 18 i Vite 5
    npm run dev          # razvoj: http://localhost:5173 (API pozivi idu na http://127.0.0.1:5000)
    npm run build        # produkcija: dist/, Flask ga posluzuje na http://127.0.0.1:5000/

Backend (u `WebApp2026`): `python -B api_server.py` (CPU).

## Struktura

| fajl | sta |
|---|---|
| `src/styles/tokens.css` | tokeni dizajn sistema (generisani iz `project/tokens.json`, obje teme; aplikacija koristi tamnu) |
| `src/styles/ds.css`, `src/ds/index.js` | stil i komponente dizajn sistema (preneseni iz `bundle.css` / `bundle.js`, ista logika) |
| `src/styles/theme.css` | tema aplikacije: mirnije vrijednosti tokena i sitne izmjene komponenti; učitava se poslije `ds.css` |
| `src/styles/app.css` | raspored čarobnjaka (stranica, koraci, kartice izbora, rezultat) |
| `src/screens/parts.jsx` | `PageHead`, `Stepper`, `ChoiceList`, `Pipeline`, `ScoreScale`, `CandidateDots`, `Foot` |
| `src/api.js`, `src/useAnalysis.js` | pozivi API-ja; analiza kao posao u pozadini (`/api/poslovi/...`) sa ekranom cekanja |
| `src/screens/DojkaScreen.jsx` | mamografija: 1–4 snimka, rezim, vrsta lezije, konture (masa puna, kalcifikacije isprekidana), skor po dojci |
| `src/screens/PlucaScreen.jsx` | CT serija (.zip) i jedan presjek (PNG/JPG): nalazi, tabela, oznake na presjeku |

## Pravila iz dizajna koja kod postuje

- konture crta interfejs preko cistog snimka (API vraca i cist snimak i koordinate kontura);
  serverske PNG slike sa crvenom/zutom konturom idu samo u „Preuzmi PNG“;
- uz svaki rezultat: referenca sa testnog skupa (iz `GET /api/modeli`) i napomena da alat nije dijagnoza;
- bez imena i ID-a pacijenta na ekranu; decimalni zarez; fokus prsten i rad tastaturom.
