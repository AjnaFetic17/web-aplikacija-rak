import React from "react";
import { AnalysisProgress, Notice, SegmentedControl } from "../ds/index.js";
import { progressSteps } from "../useAnalysis.js";
import { velicina } from "../api.js";

export const DISCLAIMER = "Istraživački alat — rezultat nije klinička dijagnoza i ne zamjenjuje radiologa.";

export function FileList({ files, onRemove, describe, disabled }) {
  if (!files.length) return null;
  return (
    <ul className="scr__files" aria-label="Izabrani fajlovi">
      {files.map((f, i) => (
        <li key={f.name + i}>
          <b title={f.name}>{describe ? describe(f) : f.name}</b>
          <span>{velicina(f.size)}</span>
          {!disabled && onRemove ? <button type="button" onClick={() => onRemove(i)} aria-label={`Ukloni ${f.name}`}>Ukloni</button> : null}
        </li>
      ))}
    </ul>
  );
}

export function Waiting({ an, domain, kicker = "analiza u toku", title, runLabel, runDetail, note }) {
  const { steps, current } = progressSteps(an.st, runLabel, runDetail);
  return (
    <AnalysisProgress domain={domain} kicker={kicker} title={title} steps={steps} current={current}
      elapsed={an.st.elapsed} estimate={an.st.estimate}
      log={[...(an.st.log || []), an.st.phase === "run" ? "obrada na serveru u toku" : null].filter(Boolean)}
      note={note} />
  );
}

export function ErrorNotice({ an }) {
  if (an.st.phase !== "error") return null;
  const pending = an.st.status === 501;
  return (
    <Notice kind={pending ? "pending" : "warn"} title={pending ? "Model još nije spreman za upotrebu" : "Analiza nije uspjela"}>
      {an.st.error}
    </Notice>
  );
}

const pct = (x) => (x == null ? "—" : `${(100 * x).toFixed(1).replace(".", ",")} %`);
const dec = (x) => (x == null ? "—" : x.toFixed(3).replace(".", ","));

/**
 * Izbor modela: posebni (usvojeni) ili kombinovani MIX v4 (u radu nije usvojen, H4).
 * vrsta: "dojka" | "ct" | "png". Kombinovani se nudi samo ako su njegovi fajlovi na serveru, a za PNG presjek nikad.
 */
export function ModelField({ vrsta, value, onChange, health, modeli }) {
  const k = modeli?.kombinirani;
  const ima = health?.modeli?.kombinirani === true && vrsta !== "png";
  const opts = [{ value: "odvojeni", label: "Posebni (usvojeni)" }, ...(ima ? [{ value: "kombinirani", label: "Kombinovani (MIX v4)" }] : [])];
  let hint;
  if (vrsta === "png") hint = "Kombinovani model nije evaluiran na PNG presjeku, pa se ovdje ne nudi. Radi posebni PNG sistem.";
  else if (!ima) hint = "Kombinovani model (MIX v4) nije dostupan: njegovi fajlovi nisu preuzeti na ovaj računar (preuzmi_modele.py --sta kombinirani).";
  else if (value === "odvojeni") hint = vrsta === "dojka"
    ? "Poseban model za mase i poseban za kalcifikacije — sistem koji je u radu usvojen."
    : "Detektor i posebni modeli malignosti (3D + 2D) — sistem koji je u radu usvojen.";
  else hint = vrsta === "dojka"
    ? `Jedan model za dojku i pluća. U radu nije usvojen (H4 nije prihvaćena). Mase na CBIS testu: promašeno ${pct(k?.mase?.promasaj_test)} naspram ${pct(k?.mase?.posebni_model?.promasaj)}, Dice ${dec(k?.mase?.dice_test)} naspram ${dec(k?.mase?.posebni_model?.S2_dice)}, AUC po dojci ${dec(k?.mase?.AUC_po_dojci_test)} naspram ${dec(k?.mase?.posebni_model?.AUC_po_dojci)}. Kalcifikacije idu iz posebnog modela (MIX nije učio na njima); blago osjetljivi režim mase nije dostupan.`
    : `Detekcija je ista; malignost pronađenih nodula daje jedan model za dojku i pluća. U radu nije usvojen: AUC ${dec(k?.ct_malignost?.AUC_na_nadjenim_nodulima)} naspram ${dec(k?.ct_malignost?.posebni_modeli_AUC)} posebnih modela (pronađeni noduli, LIDC test).`;
  return (
    <div className="scr__field">
      <span className="scr__label">Model</span>
      <SegmentedControl label="Model" value={ima ? value : "odvojeni"} onChange={onChange} options={opts} />
      <span className="scr__hint">{hint}</span>
    </div>
  );
}

export function ResultNotices({ rep, warnings }) {
  // ogranicenja: lista (CT, PNG) ili tekst sa vise redova (dojka)
  const o = rep?.ogranicenja;
  const lim = Array.isArray(o) ? o : typeof o === "string" ? o.split("\n").map((s) => s.replace(/^[-•*\s]+/, "").trim()).filter(Boolean) : [];
  return (
    <>
      {rep?.kombinirani ? (
        <Notice kind="warn" title="Kombinovani model (MIX v4) — u radu nije usvojen">
          Rezultat je dobijen jednim modelom za dojku i pluća, radi poređenja. Hipoteza H4 nije prihvaćena, pa usvojeni sistem koristi posebne modele.
        </Notice>) : null}
      {(warnings || []).map((w, i) => <Notice key={i} kind="warn" title="Upozorenje">{w}</Notice>)}
      {lim.length ? (
        <Notice kind="info" title="Ograničenja">
          <ul className="scr__list">{lim.map((x, i) => <li key={i}>{x}</li>)}</ul>
        </Notice>
      ) : null}
    </>
  );
}

export function Empty({ title, children }) {
  return (
    <div className="af-card scr__empty">
      <div><b>{title}</b><p className="scr__disc">{children}</p></div>
    </div>
  );
}
