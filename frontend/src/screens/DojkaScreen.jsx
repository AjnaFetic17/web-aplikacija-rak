import React, { useEffect, useMemo, useState } from "react";
import { BreastSummary, Button, LesionViewer, Notice, SegmentedControl, StatusBadge, UploadZone } from "../ds/index.js";
import { useAnalysis } from "../useAnalysis.js";
import { oznakaPacijentkinje } from "../pacijentkinja.js";
import { broj, download, downloadB64, png } from "../api.js";
import { ErrorNotice, FileList, ModelField, ResultNotices, Waiting } from "./shared.jsx";
import { ChoiceList, Foot, PageHead, Pipeline, ScoreScale, Stepper } from "./parts.jsx";

const STRANA = { LEFT: "lijeva", RIGHT: "desna" };
const STRANA_GEN = { LEFT: "lijeve", RIGHT: "desne" };
const VRSTA = { mass: "mase", calc: "kalcifikacije" };
const TYPES = [{ value: "oba", label: "Obje" }, { value: "mass", label: "Mase" }, { value: "calc", label: "Kalc." }];
const TYPES_TXT = { oba: "Mase i kalcifikacije", mass: "Mase", calc: "Kalcifikacije" };
const MASS_MODES = [{ value: "standard", label: "Standard" }, { value: "blago_osjetljivi", label: "Blago osjetljivi" }];
const MASS_MODE_TXT = { standard: "Standard", blago_osjetljivi: "Blago osjetljivi" };
// izmjereno na CBIS testu (clinical_predict.SENS_MASS["test"]); izvjestaj API-ja vraca iste brojeve
const MASS_MODE_HINT = {
  standard: "Mase v2: 82,4 % pronađenih masa, Dice 0,527 na CBIS testu.",
  blago_osjetljivi: "Još tri modela faze 1 i klasifikator kandidata: 83,7 % pronađenih masa, Dice 0,515 (standard 82,4 % / 0,527). Traje oko 2 min duže po snimku. Na CPU granični kandidati mogu ispasti drugačije nego na GPU, gdje je režim provjeren.",
};
const KORACI = ["Snimci", "Postavke", "Rezultat"];

function guess(name) {
  const n = name.toUpperCase();
  const side = /LEFT|_L_|\bL\b/.test(n) ? "Lijeva" : /RIGHT|_R_|\bR\b/.test(n) ? "Desna" : "Strana iz DICOM-a";
  const view = n.includes("MLO") ? "MLO" : n.includes("CC") ? "CC" : "";
  return `${side}${view ? " · " + view : ""} · ${name.toLowerCase().endsWith(".dcm") ? "DICOM" : "slika"}`;
}

export default function DojkaScreen({ modeli, apiState, health }) {
  const [files, setFiles] = useState([]);
  const [mode, setMode] = useState("skrining");
  const [types, setTypes] = useState("oba");
  const [massMode, setMassMode] = useState("standard");
  const [model, setModel] = useState("odvojeni");
  const [step, setStep] = useState(0);
  const hasMass = types !== "calc";
  // Blago osjetljivi rezim trazi jos cetiri fajla modela; ako ih nema (npr. manji paket modela), ne nudi se.
  const komb = model === "kombinirani" && health?.modeli?.kombinirani === true;
  const sensOk = health?.modeli?.dojka_mase_blago_osjetljivi !== false && !komb;
  const an = useAnalysis("dojka");
  const res = an.st.phase === "done" ? an.st.result : null;
  const ref = modeli?.dojka;
  const nonDicom = files.some((f) => !f.name.toLowerCase().endsWith(".dcm"));
  // oznaka pacijentkinje iz DICOM zaglavlja ili imena fajla (pacijentkinja.js); server provjerava ponovo
  const [oznake, setOznake] = useState([]);
  const [potvrda, setPotvrda] = useState(false);
  useEffect(() => {
    let ziv = true;
    Promise.all(files.map(oznakaPacijentkinje)).then((o) => { if (ziv) setOznake(o); });
    setPotvrda(false);
    return () => { ziv = false; };
  }, [files]);
  const spremno = oznake.length === files.length;
  const pacijentkinje = [...new Set(oznake.filter(Boolean))];
  const vise = pacijentkinje.length > 1;
  // bez oznake (npr. PNG/JPG) identitet se ne moze provjeriti: uz vise snimaka trazi se potvrda
  const bezOznake = files.length > 1 && spremno && !vise && oznake.some((o) => !o);
  const blokirano = !spremno || vise || (bezOznake && !potvrda);
  const cur = an.busy || res ? 2 : Math.min(step, 1);   // greska ili prekid: nazad na postavke, gdje se vidi poruka

  function run() {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    fd.append("mode", mode);
    fd.append("types", types === "oba" ? "mass,calc" : types);
    fd.append("rezim_mase", hasMass && sensOk ? massMode : "standard");
    if (bezOznake && potvrda) fd.append("ista_pacijentkinja", "1");
    fd.append("model", komb ? "kombinirani" : "odvojeni");
    setStep(2);
    an.start(fd);
  }
  function go(i) { an.reset(); setStep(i); }
  function novo() { an.reset(); setFiles([]); setStep(0); }

  const rez = (m) => (komb ? modeli?.kombinirani?.mase?.rezimi?.[m] : ref?.mass?.rezimi?.[m]);   // mase
  const MODE_OPTS = [
    { value: "skrining", label: "Skrining", text: "Niži prag: propušta manje nalaza, ali daje više lažnih. Za traženje sumnjivih snimaka.",
      meta: rez("skrining") ? `CBIS test · osjetljivost ${broj(rez("skrining").sens)} · specifičnost ${broj(rez("skrining").spec)}` : undefined },
    { value: "balansiran", label: "Balansiran", text: "Prag koji na validaciji balansira osjetljivost i specifičnost. Manje lažnih nalaza.",
      meta: rez("balansiran") ? `CBIS test · osjetljivost ${broj(rez("balansiran").sens)} · specifičnost ${broj(rez("balansiran").spec)}` : undefined },
  ];

  let body;
  if (cur === 0) {
    body = (
      <div className="step anim-rise">
        <section className="card" aria-label="Snimci">
          <div className="card__h">
            <h2>Dodajte snimke</h2>
            <p>Do četiri snimka iste pacijentkinje, najbolje CC i MLO pogled obje strane. DICOM daje razmjer u milimetrima.</p>
          </div>
          <UploadZone multiple accept=".dcm,.png,.jpg,.jpeg" disabled={files.length >= 4}
            title={files.length >= 4 ? "Dodata su četiri snimka" : "Prevucite snimke ovdje ili kliknite"}
            hint="DICOM (.dcm) · PNG i JPG uz upozorenje · do 4 snimka"
            onFiles={(l) => setFiles((f) => [...f, ...l].slice(0, 4))} />
          {files.length
            ? <FileList files={files} describe={(f) => guess(f.name)} onRemove={(i) => setFiles((f) => f.filter((_, k) => k !== i))} />
            : <p className="empty-line">Nema dodanih snimaka</p>}
          {vise ? <Notice kind="warn" title="Snimci različitih pacijentkinja">Dodani su snimci {pacijentkinje.length} pacijentkinje ({pacijentkinje.join(", ")}). Jedna analiza je za jednu pacijentkinju: uklonite snimke koji ne pripadaju i ostale pošaljite posebno.</Notice> : null}
          {bezOznake ? (
            <Notice kind="warn" title="Pacijentkinja se ne može provjeriti">
              Za {oznake.filter((o) => !o).length === 1 ? "jedan snimak" : "neke snimke"} nema oznake pacijentkinje (DICOM bez PatientID ili slika bez oznake u imenu).
              <label className="scr__potvrda"><input type="checkbox" checked={potvrda} onChange={(e) => setPotvrda(e.target.checked)} /> Svi snimci su iste pacijentkinje</label>
            </Notice>) : null}
          {nonDicom ? <Notice kind="warn" title="Ulaz nije DICOM">Kod PNG i JPG snimaka obrada i bitna dubina nisu poznati, pa je pouzdanost manja nego na testu. Strana i pogled se čitaju iz imena fajla (npr. LEFT_CC).</Notice> : null}
        </section>
        <div className="navbar">
          <Button domain="dojka" disabled={!files.length || blokirano} onClick={() => setStep(1)}>Dalje · postavke</Button>
          <span className="navbar__hint">{files.length ? `${files.length} ${files.length === 1 ? "snimak" : "snimka"} spremno` : "Dodajte bar jedan snimak"}</span>
        </div>
        <Notice kind="info" title="Validirano samo na CBIS-DDSM">Skenirani film. Na drugim uređajima tačnost nije mjerena.</Notice>
      </div>
    );
  } else if (cur === 1) {
    body = (
      <div className="step anim-rise">
        <section className="card" aria-label="Postavke">
          <div className="card__h">
            <h2>Kako da model radi</h2>
            <p>Režim mijenja samo prag odluke, ne i model. Brojevi uz svaki izbor izmjereni su na testnom skupu CBIS-DDSM.</p>
          </div>
          <ChoiceList label="Režim" value={mode} onChange={setMode} options={MODE_OPTS} />
          <div className="scr__field">
            <span className="scr__label">Vrsta lezije</span>
            <SegmentedControl label="Vrsta lezije" value={types} onChange={setTypes} options={TYPES} />
            <span className="scr__hint">Kalcifikacije i mase traže se odvojenim modelima; „Obje“ pokreće oba i traje duže.</span>
          </div>
          <ModelField vrsta="dojka" value={model} onChange={setModel} health={health} modeli={modeli} />
          <details className="adv">
            <summary>Napredne postavke</summary>
            <div className="adv__b">
              {hasMass ? (
                <div className="scr__field">
                  <span className="scr__label">Režim mase</span>
                  <SegmentedControl label="Režim mase" value={sensOk ? massMode : "standard"} onChange={setMassMode}
                    options={sensOk ? MASS_MODES : [MASS_MODES[0], { ...MASS_MODES[1], disabled: true,
                      title: komb ? "samo uz posebni model" : "modeli za ovaj režim nisu preuzeti" }]} />
                  <span className="scr__hint">{sensOk ? MASS_MODE_HINT[massMode]
                    : komb ? "Uz kombinovani model radi samo standardni režim mase (blago osjetljivi je validiran samo za posebni model)."
                    : MASS_MODE_HINT.standard + " Blago osjetljivi nije dostupan jer njegovi modeli (~1,6 GB) nisu preuzeti: ponovo pokrenite pokreni.command / pokreni.bat (preuzme ih same) ili preuzmi_modele.py --sta osjetljivi, pa osvježite stranicu."}</span>
                </div>
              ) : <p className="scr__hint">Režim mase se bira kad je uključena vrsta „Mase“ ili „Obje“.</p>}
            </div>
          </details>
          <dl className="recap">
            <div><dt>Snimci</dt><dd>{files.length}</dd></div>
            <div><dt>Režim</dt><dd>{mode === "skrining" ? "Skrining" : "Balansiran"}</dd></div>
            <div><dt>Vrsta lezije</dt><dd>{TYPES_TXT[types]}</dd></div>
            {hasMass ? <div><dt>Režim mase</dt><dd>{MASS_MODE_TXT[sensOk ? massMode : "standard"]}</dd></div> : null}
            <div><dt>Model</dt><dd>{komb ? "Kombinovani (MIX v4)" : "Posebni"}</dd></div>
          </dl>
        </section>
        <div className="navbar">
          <Button variant="secondary" onClick={() => setStep(0)}>Nazad</Button>
          <Button domain="dojka" disabled={apiState === "offline"} onClick={run}>Analiziraj snimke</Button>
          <span className="navbar__hint">
            {apiState === "offline" ? "Server nije dostupan — pokrenite api_server.py." : "Na CPU analiza traje oko 6–8 minuta po snimku."}
          </span>
        </div>
        <ErrorNotice an={an} />
      </div>
    );
  } else if (an.busy) {
    body = (
      <div className="step">
        <Waiting an={an} domain="dojka" title="Analiza mamografije"
          runLabel="Faza 1 i faza 2 (ResNet34-UNet)" runDetail={`${files.length} snimka · ${TYPES_TXT[types].toLowerCase()}`}
          note="Analiza mamografije na CPU traje oko 6–8 minuta po snimku. Stranica može ostati otvorena." />
        <div className="navbar">
          <Button variant="secondary" onClick={an.cancel}>Prekini čekanje</Button>
          <span className="navbar__hint">Server završava započetu analizu i kad prekinete čekanje.</span>
        </div>
      </div>
    );
  } else {
    body = <BreastResult res={res} onNew={novo} />;
  }

  const p = res ? primary(res.izvjestaj) : null;
  return (
    <main className={`page scr--dojka${cur === 2 && res ? " page--wide" : ""}`}>
      <PageHead
        title="Analiza mamografije"
        lead="Dvofazni ResNet34-UNet ocrtava mase i kalcifikacije na mamografiji i daje skor malignosti po dojci."
        facts={[{ label: "faze", value: "2", dom: true }, { label: "CPU", value: "~7 min/snimak" },
          rez(mode) ? { label: "osjetljivost (CBIS)", value: broj(rez(mode).sens) } : null].filter(Boolean)} />
      <Stepper current={cur} onGo={an.busy ? null : go}
        steps={[
          { label: KORACI[0], detail: files.length ? `${files.length} ${files.length === 1 ? "snimak" : "snimka"}` : "nijedan snimak" },
          { label: KORACI[1], detail: `${mode === "skrining" ? "skrining" : "balansiran"} · ${TYPES_TXT[types].toLowerCase()}` },
          { label: KORACI[2], detail: an.busy ? "analiza u toku" : p ? `skor ${broj(p.b.skor_malignosti, 3)}` : "čeka analizu" },
        ]} />
      {body}
      <Foot />
    </main>
  );
}

/** Dojka sa najvećim skorom (preko vrsta lezija) nosi zaključak. */
function primary(rep) {
  let best = null;
  for (const [side, per] of Object.entries(rep.dojke || {}))
    for (const [t, b] of Object.entries(per))
      if (!best || b.skor_malignosti > best.b.skor_malignosti) best = { side, t, b };
  return best;
}

function Verdict({ res }) {
  const rep = res.izvjestaj, p = primary(rep);
  if (!p) return null;
  const shots = rep.snimci.filter((s) => s.strana === p.side && s[p.t]);
  const above = p.b.sumnjivo;
  return (
    <section className="verdict anim-rise" aria-label="Zaključak">
      <span className="verdict__n">{broj(p.b.skor_malignosti, 3)}</span>
      <div className="verdict__t">
        <h2>{`Skor ${STRANA_GEN[p.side] || ""} dojke je ${above ? "iznad" : "ispod"} praga ${broj(p.b.prag, 3)}`}</h2>
        <p>{`${VRSTA[p.t]} · režim ${rep.rezim} · prag sa validacije · analiza ${broj(rep.trajanje_s, 1)} s`}</p>
      </div>
      <div className="verdict__end">
        <StatusBadge level={above ? "high" : "low"}>{above ? "Sumnjivo" : "Bez sumnjivog nalaza"}</StatusBadge>
      </div>
      <div style={{ flexBasis: "100%" }}>
        <ScoreScale score={p.b.skor_malignosti} threshold={p.b.prag} views={shots.map((s) => ({ name: s.pogled, score: s[p.t].skor_malignosti }))} />
      </div>
    </section>
  );
}

function ResultPipeline({ res }) {
  const rep = res.izvjestaj, p = primary(rep);
  if (!p) return null;
  const shots = rep.snimci.filter((s) => s.strana === p.side && s[p.t]);
  const dicom = shots.every((s) => s.fajl.toLowerCase().endsWith(".dcm"));
  const regs = shots.reduce((a, s) => a + s[p.t].regija, 0);
  return (
    <Pipeline steps={[
      { label: "ulaz", value: `${shots.length} ${shots.length === 1 ? "snimak" : "snimka"}`, sub: `${STRANA[p.side] || p.side} ${shots.map((s) => s.pogled).join(" i ")} · ${dicom ? "DICOM" : "slika"}` },
      { label: "faza 1 · ResNet34-UNet", value: `${regs} ${regs === 1 ? "regija" : "regija"}`, sub: shots.map((s) => `${s[p.t].regija} u ${s.pogled}`).join(" · ") },
      { label: "faza 2 · provjera regija", value: shots.map((s) => broj(s[p.t].pouzdanost_faze2, 3)).join(" · "), sub: `pouzdanost ${shots.map((s) => s.pogled).join(" · ")}` },
      { label: `odluka · režim ${rep.rezim}`, value: `${broj(p.b.skor_malignosti, 3)} ${p.b.sumnjivo ? "≥" : "<"} ${broj(p.b.prag, 3)}`, sub: p.b.sumnjivo ? "skor iznad praga → sumnjivo" : "skor ispod praga → bez sumnjivog nalaza" },
    ]} />
  );
}

function BreastResult({ res, onNew }) {
  const rep = res.izvjestaj, sl = res.slike;
  const [view, setView] = useState("oba");
  const [tone, setTone] = useState("normalno");
  const sides = Object.keys(rep.dojke || {});
  const anyMass = rep.snimci.some((s) => s.mass?.regija), anyCalc = rep.snimci.some((s) => s.calc?.regija);
  const title = useMemo(() => {
    const both = rep.snimci.length > 1;
    if (anyMass && anyCalc) return "Ocrtane su mase i kalcifikacije";
    if (anyMass) return both ? "Masa je ocrtana na snimcima" : "Masa je ocrtana";
    if (anyCalc) return "Ocrtane su kalcifikacije";
    return "Na snimcima nije ocrtana lezija";
  }, [rep, anyMass, anyCalc]);
  const views = [{ value: "oba", label: "Oba pogleda" }, { value: "CC", label: "CC" }, { value: "MLO", label: "MLO" }];
  return (
    <div className="res anim-rise">
      <Verdict res={res} />
      <ResultPipeline res={res} />
      <div className="sec-h">
        <h2>{title}</h2>
        <p>Konture crta aplikacija preko čistog snimka. Kliknite „Sakrij konturu“ da vidite snimak bez oznaka.</p>
      </div>
      <div className="filters">
        <div className="filters__f" style={{ width: 300 }}><span className="scr__label">Prikaz</span>
          <SegmentedControl label="Prikaz pogleda" value={view} onChange={setView} options={views} /></div>
        <div className="filters__f" style={{ width: 240 }}><span className="scr__label">Pozadina snimka</span>
          <SegmentedControl label="Pozadina snimka" value={tone} onChange={setTone} options={[{ value: "normalno", label: "Normalno" }, { value: "kontrast", label: "Kontrast" }]} /></div>
        <ul className="legend" aria-label="Legenda kontura"><li><i aria-hidden="true" />masa</li><li><i className="kalc" aria-hidden="true" />kalcifikacije</li></ul>
      </div>
      {sides.map((side) => {
        const shots = rep.snimci.filter((s) => s.strana === side && (view === "oba" || s.pogled === view));
        return (
          <div className="scr__row" key={side}>
            <div className="views" style={{ gridTemplateColumns: shots.length > 1 ? "repeat(2, minmax(0, 330px))" : "minmax(0, 380px)", filter: tone === "kontrast" ? "contrast(1.35) brightness(1.1)" : "none" }}>
              {shots.map((s) => {
                const contours = ["mass", "calc"].flatMap((t) => (s[t]?.konture || []).map((pts) => ({ points: pts, type: t === "mass" ? "masa" : "kalc" })));
                const t0 = s.mass || s.calc;
                const regs = ["mass", "calc"].filter((t) => s[t]).reduce((a, t) => a + s[t].regija, 0);
                const area = ["mass", "calc"].filter((t) => s[t]).reduce((a, t) => a + (s[t].povrsina_mm2_priblizno || 0), 0);
                return (
                  <LesionViewer key={s.ime} domain="dojka" src={png(sl[s.slika])} width={s.sirina} height={s.visina}
                    alt={`${STRANA[side] || side} dojka, ${s.pogled} pogled, sa konturama`} contours={contours}
                    tag={`${(STRANA[side] || side).toUpperCase()} · ${s.pogled}`}
                    caption={`${regs} ${regs === 1 ? "regija" : "regija"} · ≈ ${broj(area, 1)} mm² · faza 2: ${broj(t0?.pouzdanost_faze2, 3)}`
                      + (s.mass?.dodatni_kandidati?.length ? ` · ${s.mass.dodatni_kandidati.length} dodatni kandidat (blago osjetljivi)` : "")} />
                );
              })}
            </div>
            {Object.entries(rep.dojke[side]).map(([t, b]) => (
              <BreastSummary key={t} side={STRANA[side] || "desna"} title={`${(STRANA[side] || "desna") === "lijeva" ? "Lijeva" : "Desna"} dojka · ${VRSTA[t]}`}
                score={b.skor_malignosti} threshold={b.prag} suspicious={b.sumnjivo}
                label={`Skor malignosti — ${VRSTA[t]} (prosjek faza 1 i 2)`}
                views={rep.snimci.filter((s) => s.strana === side && s[t]).map((s) => ({ name: s.pogled, regions: s[t].regija, area: s[t].povrsina_mm2_priblizno, confidence: s[t].pouzdanost_faze2, score: s[t].skor_malignosti }))}
                reference={`Na CBIS testu (${VRSTA[t]}, režim ${rep.rezim}): osjetljivost ${broj(b.na_CBIS_testu.osjetljivost)} · specifičnost ${broj(b.na_CBIS_testu.specificnost)} · AUC po dojci ${broj(b.na_CBIS_testu.AUC_po_dojci)}`} />
            ))}
          </div>
        );
      })}
      {rep.mase_na_CBIS_testu ? (
        <Notice kind="info" title={`Režim mase: ${MASS_MODE_TXT[rep.rezim_mase] || "Standard"}`}>
          {`Na CBIS testu: ${broj(rep.mase_na_CBIS_testu.nadjeno * 100, 1)} % pronađenih masa, Dice ${broj(rep.mase_na_CBIS_testu.dice, 3)}`
            + (rep.rezim_mase === "blago_osjetljivi" ? ` (standard ${broj(rep.mase_na_CBIS_testu.poredjenje.standard.nadjeno * 100, 1)} % / ${broj(rep.mase_na_CBIS_testu.poredjenje.standard.dice, 3)}). Dodatni kandidati su ocrtani istom bojom kao mase.` : ".")}
        </Notice>
      ) : null}
      <ResultNotices rep={rep} warnings={res.upozorenja} />
      <div className="scr__actions">
        <Button domain="dojka" onClick={onNew}>Nova analiza</Button>
        <Button variant="secondary" onClick={() => Object.entries(sl).filter(([k]) => k.endsWith("_overlay.png")).forEach(([k, v]) => downloadB64(k, v))}>Preuzmi PNG</Button>
        <Button variant="secondary" onClick={() => download("izvjestaj_dojka.json", JSON.stringify(rep, null, 1))}>Preuzmi izvještaj (JSON)</Button>
      </div>
    </div>
  );
}
