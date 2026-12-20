import React from "react";
import { AnalysisProgress, Notice } from "../ds/index.js";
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

export function ResultNotices({ rep, warnings }) {
  // ogranicenja: lista (CT, PNG) ili tekst sa vise redova (dojka)
  const o = rep?.ogranicenja;
  const lim = Array.isArray(o) ? o : typeof o === "string" ? o.split("\n").map((s) => s.replace(/^[-•*\s]+/, "").trim()).filter(Boolean) : [];
  return (
    <>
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
