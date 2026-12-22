import React, { useEffect, useMemo, useState } from "react";
import { Button, LesionViewer, NoduleTable, Notice, SegmentedControl, UploadZone } from "../ds/index.js";
import { useAnalysis } from "../useAnalysis.js";
import { broj, download, downloadB64, png, posto, velicina } from "../api.js";
import { ErrorNotice, FileList, ModelField, ResultNotices, Waiting } from "./shared.jsx";
import { CandidateDots, ChoiceList, Foot, PageHead, Pipeline, Stepper } from "./parts.jsx";

const MODE_TXT = { standardni: "standardna", osjetljiv: "osjetljiva", vrlo_osjetljiv: "vrlo osjetljiva", stroga: "stroga", standardna: "standardna", osjetljiva: "osjetljiva" };
const CT_MODES = [
  { value: "standardni", label: "Standardna", text: "Najmanje lažnih nalaza. Prijavljuje samo ono u šta je model siguran." },
  { value: "osjetljiv", label: "Osjetljiva", text: "Nalazi više nodula, ali i više lažnih nalaza po skenu." },
  { value: "vrlo_osjetljiv", label: "Vrlo osjetljiva", text: "Najviše pronađenih nodula; pregled liste traje duže." },
];
const PNG_MODES = [
  { value: "stroga", label: "Stroga", text: "Prijavljuje samo najizraženije nalaze na presjeku." },
  { value: "standardna", label: "Standardna", text: "Srednji prag; polazni izbor za jedan presjek." },
  { value: "osjetljiva", label: "Osjetljiva", text: "Nalazi više nodula uz više lažnih nalaza." },
];
const KORACI = ["Snimak", "Postavke", "Rezultat"];

export default function PlucaScreen({ modeli, apiState, health }) {
  // poslije osvjezavanja otvori onaj ulaz cija analiza se nastavlja (useAnalysis je pamti u sesiji)
  const [input, setInput] = useState(() => {
    try { return !sessionStorage.getItem("analiza:ct") && sessionStorage.getItem("analiza:pluca-presjek") ? "png" : "ct"; }
    catch { return "ct"; }
  });
  const [ctFile, setCtFile] = useState(null);
  const [pngFile, setPngFile] = useState(null);
  const [ctMode, setCtMode] = useState("standardni");
  const [pngMode, setPngMode] = useState("standardna");
  const [ctModel, setCtModel] = useState("odvojeni");
  const [step, setStep] = useState(0);
  const anCt = useAnalysis("ct"), anPng = useAnalysis("pluca-presjek");
  const isCt = input === "ct";
  const an = isCt ? anCt : anPng, file = isCt ? ctFile : pngFile, mode = isCt ? ctMode : pngMode;
  const res = an.st.phase === "done" ? an.st.result : null;
  const url = useMemo(() => (pngFile ? URL.createObjectURL(pngFile) : null), [pngFile]);
  useEffect(() => () => url && URL.revokeObjectURL(url), [url]);
  const komb = ctModel === "kombinirani" && health?.modeli?.kombinirani === true;
  const cur = an.busy || res ? 2 : Math.min(step, 1);   // greska ili prekid: nazad na postavke, gdje se vidi poruka

  function run() {
    const fd = new FormData(); fd.append("file", file); fd.append("mode", mode);
    fd.append("model", isCt && komb ? "kombinirani" : "odvojeni");
    setStep(2); an.start(fd);
  }
  function go(i) { an.reset(); setStep(i); }
  function novo() { an.reset(); (isCt ? setCtFile : setPngFile)(null); setStep(0); }

  const rezOf = (m) => (isCt ? modeli?.ct?.rezimi?.[m] : modeli?.pluca_presjek?.rezimi?.[m]);
  const modeOpts = (isCt ? CT_MODES : PNG_MODES).map((o) => {
    const r = rezOf(o.value);
    return { ...o, meta: r ? `LIDC test · ${posto(r.osjetljivost)} nodula · ${broj(isCt ? r.lazni_po_skenu : r.lazni_po_presjeku, 2)} lažnih po ${isCt ? "skenu" : "presjeku"}` : undefined };
  });

  let body;
  if (cur === 0) {
    body = (
      <div className="step anim-rise">
        <section className="card" aria-label="Snimak">
          <div className="card__h">
            <h2>Šta analizirate</h2>
            <p>Cijela CT serija daje promjer nodula i procjenu malignosti. Jedan presjek kao slika daje samo položaj nalaza.</p>
          </div>
          <ChoiceList label="Vrsta ulaza" value={input} onChange={setInput} options={[
            { value: "ct", label: "CT serija (.zip)", text: "Svi DICOM presjeci jedne serije u jednom .zip fajlu.", meta: "3D detektor · na CPU oko 7 minuta" },
            { value: "png", label: "Jedan presjek (PNG/JPG)", text: "Jedan aksijalni presjek u plućnom prozoru, najbolje 512 × 512.", meta: "2D detektor · na CPU nekoliko sekundi" },
          ]} />
          <UploadZone accept={isCt ? ".zip" : ".png,.jpg,.jpeg"}
            title={isCt ? "Prevucite .zip sa serijom ili kliknite" : "Prevucite presjek ovdje ili kliknite"}
            hint={isCt ? "Svi DICOM presjeci jedne serije · do 1 GB" : "PNG ili JPG · presjek u plućnom prozoru"}
            onFiles={(l) => (isCt ? setCtFile : setPngFile)(l[0])} />
          {file ? <FileList files={[file]} onRemove={() => (isCt ? setCtFile : setPngFile)(null)} />
            : <p className="empty-line">{isCt ? "Nema dodane serije" : "Nema dodanog presjeka"}</p>}
        </section>
        <div className="navbar">
          <Button disabled={!file} onClick={() => setStep(1)}>Dalje · postavke</Button>
          <span className="navbar__hint">{file ? `${file.name} · ${velicina(file.size)}` : `Dodajte ${isCt ? "seriju" : "presjek"} da nastavite`}</span>
        </div>
        {isCt
          ? <Notice kind="info" title="Nodul i procjena malignosti">{`Model traži nodule od 3 mm naviše i za svaki nađeni nodul daje procjenu malignosti, koja uglavnom prati veličinu nodula (ocjena radiologa, ne patohistologija). Validirano samo na LIDC-IDRI (${modeli?.ct?.skenova_test ?? 153} test skena).`}</Notice>
          : <Notice kind="info" title="Manje informacija nego CT serija">{`PNG nema Hounsfieldove jedinice, veličinu piksela ni susjedne presjeke, pa se promjer ne procjenjuje. Validirano na LIDC-IDRI (${modeli?.pluca_presjek?.presjeka_test ?? 1732} test presjeka).`}</Notice>}
      </div>
    );
  } else if (cur === 1) {
    body = (
      <div className="step anim-rise">
        <section className="card" aria-label="Postavke">
          <div className="card__h">
            <h2>Radna tačka i model</h2>
            <p>Radna tačka je prag druge faze: mijenja samo koliko se nalaza prijavljuje, ne i model. Brojevi su izmjereni na testnom skupu LIDC-IDRI.</p>
          </div>
          <ChoiceList label="Radna tačka" value={mode} onChange={isCt ? setCtMode : setPngMode} options={modeOpts} />
          <ModelField vrsta={isCt ? "ct" : "png"} value={ctModel} onChange={setCtModel} health={health} modeli={modeli} />
          <dl className="recap">
            <div><dt>Ulaz</dt><dd>{isCt ? "CT serija" : "Jedan presjek"}</dd></div>
            <div><dt>Fajl</dt><dd style={{ overflow: "hidden", textOverflow: "ellipsis" }}>{file ? file.name : "—"}</dd></div>
            <div><dt>Radna tačka</dt><dd>{MODE_TXT[mode]}</dd></div>
            <div><dt>Model</dt><dd>{isCt && komb ? "Kombinovani (MIX v4)" : "Posebni"}</dd></div>
          </dl>
        </section>
        <div className="navbar">
          <Button variant="secondary" onClick={() => setStep(0)}>Nazad</Button>
          <Button disabled={apiState === "offline"} onClick={run}>{isCt ? "Analiziraj CT seriju" : "Analiziraj presjek"}</Button>
          <span className="navbar__hint">
            {apiState === "offline" ? "Server nije dostupan — pokrenite api_server.py."
              : isCt ? "Na CPU analiza traje oko 7 minuta." : "Na CPU analiza traje nekoliko sekundi (prvi put duže, dok se modeli učitaju)."}
          </span>
        </div>
        <ErrorNotice an={an} />
      </div>
    );
  } else if (an.busy) {
    body = (
      <div className="step">
        <Waiting an={an} domain="pluca" title={isCt ? "Analiza CT serije" : "Analiza presjeka"}
          runLabel={isCt ? "3D detektor i druga faza" : "2D detektor i druga faza"}
          runDetail={isCt ? "izotropno 1 mm · original + ogledalo · tri modela druge faze" : "slika + ogledalo · isječak 96 × 96 oko kandidata"}
          note={isCt ? "Analiza CT-a na CPU traje oko 7 minuta. Stranica može ostati otvorena." : undefined} />
        <div className="navbar">
          <Button variant="secondary" onClick={an.cancel}>Prekini čekanje</Button>
          <span className="navbar__hint">Server završava započetu analizu i kad prekinete čekanje.</span>
        </div>
      </div>
    );
  } else {
    body = isCt ? <CtResult res={res} onNew={novo} /> : <PngResult res={res} url={url || png(res.slike?.["presjek.png"])} onNew={novo} />;
  }

  const nod = res?.izvjestaj?.nodule || [];
  return (
    <main className={`page scr--pluca${cur === 2 && res ? " page--wide" : ""}`}>
      <PageHead
        title="Detekcija nodula na CT-u"
        lead="3D UNet predlaže kandidate na cijeloj seriji, a druga faza odbacuje lažne nalaze. Za jedan presjek radi 2D detektor."
        facts={[{ label: "faze", value: "2", dom: true },
          modeli?.ct?.CPM ? { label: "CPM (LIDC test)", value: broj(modeli.ct.CPM, 3) } : null,
          { label: "CPU", value: isCt ? "~7 min" : "~10 s" }].filter(Boolean)} />
      <Stepper current={cur} onGo={an.busy ? null : go}
        steps={[
          { label: KORACI[0], detail: file ? (isCt ? "CT serija" : "jedan presjek") : "nije dodan" },
          { label: KORACI[1], detail: `radna tačka · ${MODE_TXT[mode]}` },
          { label: KORACI[2], detail: an.busy ? "analiza u toku" : res ? `${nod.length} ${isCt ? "nodula" : "nalaza"}` : "čeka analizu" },
        ]} />
      {body}
      <Foot />
    </main>
  );
}

function MalignancyWarning({ m }) {
  // uvijek vidljivo kad API posalje procjenu malignosti (odluka vlasnice: prikaz samo uz upozorenje)
  if (!m) return null;
  const thr = 1 / (1 + Math.exp(-m["prag_youden(val)"]));
  return (
    <div style={{ marginTop: 12 }}>
      <Notice kind="warn" title="Procjena malignosti — oprez">
        {`Procjena malignosti uglavnom prati veličinu nodula; AUC ${broj(m["auc_na_nadjenim_nodulima(test)"], 2)} na pronađenim nodulima (LIDC test, ${m.n_test} nodula); ocjena radiologa, ne patohistologija. „Sumnjivo“ = skor iznad praga sa validacije ${broj(thr, 3)} (Youden).`}
      </Notice>
    </div>
  );
}

function Verdict({ res, isCt }) {
  const rep = res.izvjestaj, nod = rep.nodule || [];
  const total = isCt ? rep.tacaka_kandidata : rep.kandidata_detektora;
  const ref = rep.na_LIDC_testu || {};
  return (
    <section className="verdict anim-rise" aria-label="Zaključak">
      <span className="verdict__n">{nod.length}</span>
      <div className="verdict__t">
        <h2>{nod.length
          ? `Prijavljeno ${nod.length} ${nod.length === 1 ? (isCt ? "nodul" : "nalaz") : (isCt ? "nodula" : "nalaza")} od ${total} kandidata`
          : `Nijedan od ${total} kandidata nije prijavljen`}</h2>
        <p>{`radna tačka ${MODE_TXT[rep.rezim]} · analiza ${broj(rep.trajanje_s, 1)} s · na LIDC testu ${posto(ref.osjetljivost)} osjetljivost`}</p>
      </div>
      {total ? <div style={{ flexBasis: "100%" }}><CandidateDots total={total} kept={nod.length} what={isCt ? "kandidata 3D detektora" : "kandidata detektora"} /></div> : null}
    </section>
  );
}

function ResultPipeline({ res, isCt }) {
  const rep = res.izvjestaj, nod = rep.nodule || [], s = rep.serija || {};
  const total = isCt ? rep.tacaka_kandidata : rep.kandidata_detektora;
  const d = nod.map((n) => n.promjer_mm_procjena).filter((x) => x != null);
  return (
    <Pipeline steps={isCt ? [
      { label: "ulaz", value: `${s.presjeka ?? "?"} presjeka`, sub: `${broj(s.piksel_mm, 3)} mm/px · razmak ${broj(s.razmak_presjeka_mm, 1)} mm` },
      { label: "faza 1 · 3D UNet", value: `${total} kandidata`, sub: "detektor predlaže sumnjiva mjesta (original + ogledalo)" },
      { label: "faza 2 · lažni nalazi", value: `${total - nod.length} odbačeno`, sub: `prag sa validacije ${broj(rep.prag_faze2, 3)}` },
      { label: `izlaz · ${MODE_TXT[rep.rezim]}`, value: `${nod.length} ${nod.length === 1 ? "nodul" : "nodula"}`, sub: d.length ? `promjer ${broj(Math.min(...d), 1)}–${broj(Math.max(...d), 1)} mm` : "bez prijavljenih nodula" },
    ] : [
      { label: "ulaz", value: "1 presjek", sub: `${rep.sirina ?? "?"} × ${rep.visina ?? "?"} px · bez veličine piksela` },
      { label: "detektor · 2D UNet", value: `${total} kandidata`, sub: "slika + ogledalo · lokalni maksimumi" },
      { label: "faza 2 · lažni nalazi", value: `${total - nod.length} odbačeno`, sub: `prag sa validacije ${broj(rep.prag_faze2, 2)}` },
      { label: `izlaz · ${MODE_TXT[rep.rezim]}`, value: `${nod.length} ${nod.length === 1 ? "nalaz" : "nalaza"}`, sub: "promjer se ne procjenjuje" },
    ]} />
  );
}

function CtResult({ res, onNew }) {
  const rep = res.izvjestaj, sl = res.slike, all = rep.nodule || [], meta = rep.serija || {};
  const [sel, setSel] = useState(all[0]?.nodula);
  const [minD, setMinD] = useState("0"), [minP, setMinP] = useState("0"), [sort, setSort] = useState("prob");
  const rows = all.map((n) => ({ id: n.nodula, prob: n.vjerovatnoca, diameter: n.promjer_mm_procjena, slice: n.presjek,
    malig: n.skor_malignosti, maligSus: n["sumnjivo_maligno(youden)"] }))
    .filter((r) => r.diameter >= Number(minD) && r.prob >= Number(minP))
    .sort({ prob: (a, b) => b.prob - a.prob, diameter: (a, b) => b.diameter - a.diameter, slice: (a, b) => a.slice - b.slice }[sort]);
  const cur = all.find((n) => n.nodula === sel) || all[0];
  const sortLabel = { prob: "vjerovatnoći", diameter: "promjeru", slice: "presjeku" }[sort];
  return (
    <div className="res anim-rise">
      <Verdict res={res} isCt />
      <ResultPipeline res={res} isCt />
      {all.length ? (
        <>
          <div className="sec-h">
            <h2>Nodul #{cur.nodula} · presjek {cur.presjek} / {meta.presjeka ?? "?"}</h2>
            <p>Izaberite red u tabeli da vidite presjek tog nodula. Krug sa oznakom #N pokazuje položaj.</p>
          </div>
          <div className="filters">
            <div className="filters__f" style={{ width: 240 }}><span className="scr__label">Najmanji promjer</span>
              <SegmentedControl label="Najmanji promjer" value={minD} onChange={setMinD} options={[{ value: "0", label: "Svi" }, { value: "4", label: "≥ 4 mm" }, { value: "6", label: "≥ 6 mm" }]} /></div>
            <div className="filters__f" style={{ width: 200 }}><span className="scr__label">Vjerovatnoća</span>
              <SegmentedControl label="Najmanja vjerovatnoća" value={minP} onChange={setMinP} options={[{ value: "0", label: "Sve" }, { value: "0.9", label: "≥ 0,90" }]} /></div>
            <div className="filters__f" style={{ width: 300 }}><span className="scr__label">Poredaj po</span>
              <SegmentedControl label="Poredaj po" value={sort} onChange={setSort} options={[{ value: "prob", label: "Vjerovatnoći" }, { value: "diameter", label: "Promjeru" }, { value: "slice", label: "Presjeku" }]} /></div>
            <span className="filters__count">{`prikazano ${rows.length} od ${all.length}`}</span>
          </div>
          <div className="scr__pair">
            <LesionViewer domain="pluca" src={png(sl[cur.slika_cista])} width={meta.sirina || 512} height={meta.visina || 512}
              alt={`Aksijalni CT presjek ${cur.presjek} sa nodulom ${cur.nodula}`}
              markers={all.filter((n) => n.presjek === cur.presjek).map((n) => ({ x: n.kolona, y: n.red, r: n.r_px, label: `#${n.nodula}`, active: n.nodula === cur.nodula }))}
              tag={`PRESJEK ${cur.presjek} / ${meta.presjeka ?? "?"}`}
              caption={`#${cur.nodula} · ≈ ${broj(cur.promjer_mm_procjena, 1)} mm · ${broj(meta.piksel_mm, 3)} mm/px`
                + (cur.skor_malignosti != null ? ` · malignost ${broj(cur.skor_malignosti)}${cur["sumnjivo_maligno(youden)"] ? " (sumnjivo)" : ""}` : "")} />
            <div className="card" style={{ padding: 16 }}>
              <NoduleTable rows={rows} selected={cur.nodula} onSelect={setSel} totalSlices={meta.presjeka}
                caption={`${rows.length} od ${all.length} nodula · poredano po ${sortLabel}`} />
              {!rows.length ? <p className="scr__disc">Nijedan nodul ne prolazi izabrane filtere. Proširite promjer ili vjerovatnoću.</p> : null}
              <MalignancyWarning m={rep.malignost} />
            </div>
          </div>
        </>
      ) : <Notice kind="info" title="Nije prijavljen nijedan nodul">Na izabranoj radnoj tački sistem nije prijavio nalaz. Osjetljivija radna tačka prijavljuje više nalaza uz više lažnih.</Notice>}
      <ResultNotices rep={rep} warnings={res.upozorenja} />
      <div className="scr__actions">
        <Button onClick={onNew}>Nova analiza</Button>
        <Button variant="secondary" disabled={!all.length} onClick={() => all.forEach((n) => sl[n.slika] && downloadB64(n.slika, sl[n.slika]))}>Preuzmi slike nodula</Button>
        <Button variant="secondary" onClick={() => download("izvjestaj_ct.json", JSON.stringify(rep, null, 1))}>Preuzmi izvještaj (JSON)</Button>
      </div>
    </div>
  );
}

function PngResult({ res, url, onNew }) {
  const rep = res.izvjestaj, all = rep.nodule || [];
  const [sel, setSel] = useState(all[0]?.id);
  const [minP, setMinP] = useState("0");
  const rows = all.filter((n) => n.vjerovatnoca >= Number(minP));
  const f = rep.skaliranje || 1, w = rep.sirina || 512, h = rep.visina || 512;
  return (
    <div className="res anim-rise">
      <Verdict res={res} isCt={false} />
      <ResultPipeline res={res} isCt={false} />
      <div className="sec-h">
        <h2>{all.length ? "Nalazi na presjeku" : "Na presjeku nije prijavljen nalaz"}</h2>
        {all.length ? <p>Izaberite red u tabeli da istaknete nalaz na slici.</p> : null}
      </div>
      {all.length ? (
        <div className="filters">
          <div className="filters__f" style={{ width: 200 }}><span className="scr__label">Vjerovatnoća</span>
            <SegmentedControl label="Najmanja vjerovatnoća" value={minP} onChange={setMinP} options={[{ value: "0", label: "Sve" }, { value: "0.9", label: "≥ 0,90" }]} /></div>
          <span className="filters__count">{`prikazano ${rows.length} od ${all.length}`}</span>
        </div>
      ) : null}
      <div className="scr__pair">
        <LesionViewer domain="pluca" src={url} width={w} height={h} alt="Učitani presjek sa označenim nalazima"
          markers={rows.map((n) => ({ x: n.kolona, y: n.red, r: 14 / f, label: `#${n.id}`, active: n.id === sel }))}
          tag="JEDAN PRESJEK" caption={all.length ? `${all.length} ${all.length === 1 ? "nalaz" : "nalaza"} · promjer se ne procjenjuje` : "bez prijavljenih nalaza"} />
        <div className="card" style={{ padding: 16 }}>
          {all.length ? (
            <div className="af-table-wrap">
              <table className="af-table">
                <caption className="af-table__cap">{`${rows.length} od ${all.length} nalaza · poredano po vjerovatnoći`}</caption>
                <thead><tr><th scope="col">#</th><th scope="col">Vjerovatnoća nodula</th>{rep.malignost ? <th scope="col" className="num">Malignost</th> : null}<th scope="col" className="num">Položaj (red, kolona)</th></tr></thead>
                <tbody>
                  {rows.map((n) => (
                    <tr key={n.id} tabIndex={0} aria-selected={n.id === sel} className={n.id === sel ? "is-on" : undefined}
                      onClick={() => setSel(n.id)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setSel(n.id); } }}>
                      <td className="af-table__id">#{n.id}</td>
                      <td><span className="af-table__prob"><span className="af-table__bar"><span style={{ width: `${n.vjerovatnoca * 100}%` }} /></span>
                        <span className="af-table__pv">{broj(n.vjerovatnoca)}</span></span></td>
                      {rep.malignost ? <td className="num">{n.skor_malignosti == null ? "—" : broj(n.skor_malignosti)}
                        {n["sumnjivo_maligno(youden)"] ? <span className="af-table__flag"> sumnjivo</span> : null}</td> : null}
                      <td className="num">{`${Math.round(n.red)}, ${Math.round(n.kolona)}`}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : <p className="scr__disc">Na izabranoj radnoj tački sistem nije prijavio nodul na ovom presjeku. Osjetljivija radna tačka prijavljuje više nalaza uz više lažnih.</p>}
          {all.length ? <MalignancyWarning m={rep.malignost} /> : null}
        </div>
      </div>
      <ResultNotices rep={rep} warnings={res.upozorenja} />
      <div className="scr__actions">
        <Button onClick={onNew}>Nova analiza</Button>
        <Button variant="secondary" onClick={() => res.slike["nalazi.png"] && downloadB64("nalazi.png", res.slike["nalazi.png"])}>Preuzmi PNG</Button>
        <Button variant="secondary" onClick={() => download("izvjestaj_presjek.json", JSON.stringify(rep, null, 1))}>Preuzmi izvještaj (JSON)</Button>
      </div>
    </div>
  );
}
