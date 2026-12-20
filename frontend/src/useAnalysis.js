import { useEffect, useRef, useState } from "react";
import { submitJob, waitJob } from "./api.js";

// Id posla se pamti u sesiji preglednika, da osvjezavanje stranice ne izgubi analizu: server posao
// drzi sat vremena (api_server.py), pa se interfejs po ponovnom ucitavanju zakaci na isti posao.
const KLJUC = (kind) => `analiza:${kind}`;
const zapamti = (kind, id) => { try { sessionStorage.setItem(KLJUC(kind), id); } catch { /* privatni rezim */ } };
const zaboravi = (kind) => { try { sessionStorage.removeItem(KLJUC(kind)); } catch { /* privatni rezim */ } };
const procitaj = (kind) => { try { return sessionStorage.getItem(KLJUC(kind)); } catch { return null; } };

/**
 * Jedna analiza kao posao u pozadini.
 * phase: "idle" | "upload" | "queue" | "run" | "done" | "error"
 */
export function useAnalysis(kind) {
  const [st, setSt] = useState({ phase: "idle" });
  const ctl = useRef(null);

  /** Prati posao `id` do kraja. Vrijeme se uzima sa servera, pa je tacno i poslije osvjezavanja. */
  async function follow(id, ac) {
    let proteklo = 0;
    try {
      const res = await waitJob(id, (j) => {
        proteklo = j.proteklo_s ?? proteklo;
        setSt((s) => ({
          ...s, phase: j.stanje === "radi" ? "run" : j.stanje === "u_redu" ? "queue" : s.phase,
          elapsed: j.proteklo_s, estimate: j.ocekivano_s, ahead: j.u_redu_ispred,
        }));
      }, ac.signal);
      if (ac.signal.aborted) return;
      setSt({ phase: "done", result: res, elapsed: proteklo, job: id });
    } catch (e) {
      if (e.aborted) return;
      zaboravi(kind);
      if (e.status === 404) {
        setSt({ phase: "idle", notice: "Prethodna analiza više nije na serveru (server je ponovo pokrenut ili je prošlo više od sat vremena)." });
        return;
      }
      setSt({ phase: "error", error: e.message, status: e.status });
    }
  }

  // poslije osvjezavanja stranice: nastavi posao koji je zapamcen u ovoj sesiji
  useEffect(() => {
    const id = procitaj(kind);
    if (!id) return undefined;
    const ac = new AbortController(); ctl.current = ac;
    setSt({ phase: "queue", job: id, log: [`nastavljam posao ${id}`], elapsed: 0 });
    follow(id, ac);
    return () => ac.abort();
  }, [kind]);   // eslint-disable-line react-hooks/exhaustive-deps

  async function start(form) {
    ctl.current?.abort();
    zaboravi(kind);
    const ac = new AbortController(); ctl.current = ac;
    const t0 = Date.now();
    setSt({ phase: "upload", upload: 0, elapsed: 0, log: [] });
    let id;
    try {
      id = await submitJob(kind, form, (f) => setSt((s) => ({ ...s, upload: f, elapsed: (Date.now() - t0) / 1000 })));
    } catch (e) {
      setSt({ phase: "error", error: e.message, status: e.status });
      return;
    }
    if (ac.signal.aborted) return;
    zapamti(kind, id);
    setSt((s) => ({ ...s, phase: "queue", job: id, log: [...(s.log || []), `posao ${id} primljen`] }));
    await follow(id, ac);
  }

  function cancel() {
    ctl.current?.abort(); zaboravi(kind);
    setSt({ phase: "idle", notice: "Čekanje je prekinuto. Server završava započetu analizu, ali rezultat se neće prikazati." });
  }
  function reset() { ctl.current?.abort(); zaboravi(kind); setSt({ phase: "idle" }); }
  return { st, start, cancel, reset, busy: ["upload", "queue", "run"].includes(st.phase) };
}

export function progressSteps(st, runLabel, runDetail) {
  const steps = [
    { label: "Slanje fajlova", detail: st.phase === "upload" ? `${Math.round((st.upload || 0) * 100)}%` : undefined },
    { label: "Čekanje u redu", detail: st.ahead ? `ispred: ${st.ahead}` : undefined },
    { label: runLabel, detail: runDetail },
    { label: "Izvještaj i slike" },
  ];
  const current = { upload: 0, queue: 1, run: 2, done: 4 }[st.phase] ?? 0;
  return { steps, current };
}
