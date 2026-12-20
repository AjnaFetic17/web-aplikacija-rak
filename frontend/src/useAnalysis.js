import { useRef, useState } from "react";
import { submitJob, waitJob } from "./api.js";

/**
 * Jedna analiza kao posao u pozadini.
 * phase: "idle" | "upload" | "queue" | "run" | "done" | "error"
 */
export function useAnalysis(kind) {
  const [st, setSt] = useState({ phase: "idle" });
  const ctl = useRef(null);

  async function start(form) {
    ctl.current?.abort();
    const ac = new AbortController(); ctl.current = ac;
    const t0 = Date.now();
    setSt({ phase: "upload", upload: 0, elapsed: 0, log: [] });
    try {
      const id = await submitJob(kind, form, (f) => setSt((s) => ({ ...s, upload: f, elapsed: (Date.now() - t0) / 1000 })));
      setSt((s) => ({ ...s, phase: "queue", job: id, log: [...s.log, `posao ${id} primljen`] }));
      const res = await waitJob(id, (j) => setSt((s) => ({
        ...s, phase: j.stanje === "radi" ? "run" : j.stanje === "u_redu" ? "queue" : s.phase,
        elapsed: j.proteklo_s, estimate: j.ocekivano_s, ahead: j.u_redu_ispred,
      })), ac.signal);
      if (ac.signal.aborted) return;
      setSt({ phase: "done", result: res, elapsed: (Date.now() - t0) / 1000 });
    } catch (e) {
      if (e.aborted) { setSt({ phase: "idle", notice: "Čekanje je prekinuto. Server završava započetu analizu, ali rezultat se neće prikazati." }); return; }
      setSt({ phase: "error", error: e.message, status: e.status });
    }
  }

  function cancel() { ctl.current?.abort(); }
  function reset() { ctl.current?.abort(); setSt({ phase: "idle" }); }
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
