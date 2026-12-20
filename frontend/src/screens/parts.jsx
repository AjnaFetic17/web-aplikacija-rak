import React from "react";
import { broj } from "../api.js";

/** Zajednički dijelovi čarobnjaka: zaglavlje stranice, koraci, traka obrade i figure u rezultatu. */

/** Zaglavlje: naslov, jedna rečenica objašnjenja i nekoliko mjerenih brojeva sa strane. */
export function PageHead({ title, lead, facts = [] }) {
  return (
    <div className="phead">
      <div className="phead__t">
        <h1>{title}</h1>
        {lead ? <p className="phead__lead">{lead}</p> : null}
      </div>
      {facts.length ? (
        <div className="facts">
          {facts.map((f) => (
            <div key={f.label} className={f.dom ? "fact fact--dom" : "fact"}>
              <b>{f.value}</b><span>{f.label}</span>
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
}

/**
 * Tri koraka. `current` je indeks (0,1,2); na korak se može vratiti samo unazad
 * i samo kad `onGo` postoji (dok analiza radi, koraci su zaključani).
 */
export function Stepper({ steps, current, onGo }) {
  return (
    <ol className="stepper" aria-label="Koraci">
      {steps.map((s, i) => {
        const state = i < current ? "is-done" : i === current ? "is-now" : "is-todo";
        const back = onGo && i < current;
        const inner = (
          <>
            <em aria-hidden="true">{i < current ? "✓" : i + 1}</em>
            <span className="lab"><b>{s.label}</b><span>{s.detail || ""}</span></span>
          </>
        );
        return (
          <li key={s.label} aria-current={i === current ? "step" : undefined}>
            {back
              ? <button type="button" className={state} onClick={() => onGo(i)}>{inner}</button>
              : <span className={`st ${state}`}>{inner}</span>}
          </li>
        );
      })}
    </ol>
  );
}

/** Izbor radne tačke / režima kao kartice sa objašnjenjem i mjerenim brojem. */
export function ChoiceList({ label, value, onChange, options }) {
  return (
    <div className="choices" role="radiogroup" aria-label={label}>
      {options.map((o) => {
        const on = o.value === value;
        return (
          <button key={o.value} type="button" role="radio" aria-checked={on}
            className={on ? "choice is-on" : "choice"} onClick={() => onChange(o.value)}>
            <span className="choice__r" aria-hidden="true" />
            <span className="choice__b">
              <b>{o.label}</b>
              {o.text ? <span>{o.text}</span> : null}
              {o.meta ? <em>{o.meta}</em> : null}
            </span>
          </button>
        );
      })}
    </div>
  );
}

/** Kako je nastao rezultat: ulaz → faza 1 → faza 2 → izlaz. */
export function Pipeline({ steps }) {
  return (
    <section aria-label="Kako je nastao rezultat" className="pipe">
      {steps.map((s, i) => (
        <div className="pipe__s anim-rise" key={i} style={{ "--d": `${i * 50}ms` }}>
          <b>{s.label}</b><strong>{s.value}</strong><span>{s.sub}</span>
        </div>
      ))}
    </section>
  );
}

export function Foot({ source }) {
  return (
    <footer className="foot">
      <span>Istraživački alat — rezultat nije klinička dijagnoza i ne zamjenjuje radiologa.</span>
      <span>{`unet · dojka_i_pluca (2026)${source ? " · " + source : ""}`}</span>
    </footer>
  );
}

/** Svaki krug je jedan kandidat; puni = prijavljen, prazni = odbačen u drugoj fazi. */
export function CandidateDots({ total, kept, what = "kandidata detektora" }) {
  const MAX = 240;
  const n = Math.min(total, MAX), k = Math.min(kept, n);
  const dots = Array.from({ length: n }, (_, i) => i < k);
  return (
    <figure className="fig" aria-label={`${total} ${what}: ${kept} prijavljeno, ${total - kept} odbačeno u fazi 2`}>
      <div className="dots__legend"><span className="k">{`● ${kept} prijavljeno`}</span><span className="d">{`○ ${total - kept} odbačeno u fazi 2`}</span></div>
      <div className="dots" aria-hidden="true">
        {dots.map((on, i) => <span key={i} className={`anim-dot ${on ? "kept" : "drop"}`} style={{ "--d": `${Math.min(600, i * 6)}ms` }} />)}
      </div>
      <figcaption>{`svaki krug je jedan od ${total} ${what}${total > MAX ? ` (prikazano prvih ${MAX})` : ""} · poredano po ishodu`}</figcaption>
    </figure>
  );
}

/** Skala skora malignosti: prag, skor dojke (pun krug) i pogledi (prazni krugovi). */
export function ScoreScale({ score, threshold, views }) {
  // osa je uvijek 0–1, jer je skor vjerovatnoća: dvije analize se tako mogu uporediti
  const pc = (x) => `${Math.min(100, Math.max(0, x * 100))}%`;
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1];
  const vtxt = views.map((v) => `${v.name} ${broj(v.score, 3)}`).join(" · ");
  return (
    <figure className="fig"
      aria-label={`Skor malignosti na skali od 0 do 1: dojka ${broj(score, 3)}, ${vtxt}, prag ${broj(threshold, 3)}`}>
      <div className="scale">
        <span className="scale__lab anim-fade" style={{ left: pc(threshold), "--d": "150ms" }}>{`prag ${broj(threshold, 3)}`}</span>
        <span className="scale__val anim-fade" style={{ left: pc(score), "--d": "260ms" }}>{broj(score, 3)}</span>
        <span className="scale__track anim-track" aria-hidden="true" />
        <span className="scale__zone anim-track" aria-hidden="true" style={{ left: pc(threshold), "--d": "120ms" }} />
        <span className="scale__thr anim-line" aria-hidden="true" style={{ left: pc(threshold), "--d": "150ms" }} />
        {views.map((v, i) => <span key={"v" + i} className="scale__view anim-dot" aria-hidden="true" style={{ left: pc(v.score), "--d": `${200 + i * 40}ms` }} />)}
        <span className="scale__main anim-dot" aria-hidden="true" style={{ left: pc(score), "--d": "260ms" }} />
        {ticks.map((t, i) => <span key={"t" + i} className="scale__tick" style={{ left: pc(t) }}>{i === 0 ? "0" : broj(t, 1)}</span>)}
      </div>
      <figcaption>{`pun krug: skor dojke · prazni krugovi: pojedinačni pogledi (${vtxt}) · roza zona je iznad praga`}</figcaption>
    </figure>
  );
}
