// Pozivi prema WebApp2026/api_server.py. Analize idu kao poslovi u pozadini (POST /api/poslovi/<vrsta>),
// a stanje se prati sa GET /api/poslovi/<id>, da ekran cekanja zna koliko je proteklo.

export async function getJSON(url) {
  const r = await fetch(url);
  const j = await r.json().catch(() => ({ ok: false, greska: `HTTP ${r.status}` }));
  if (!r.ok || j.ok === false) throw Object.assign(new Error(j.greska || `HTTP ${r.status}`), { status: r.status });
  return j;
}

/** Posalje formu kao posao; onUpload(0..1) prati slanje fajlova. Vraca id posla. */
export function submitJob(kind, form, onUpload) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open("POST", `/api/poslovi/${kind}`);
    x.upload.onprogress = (e) => e.lengthComputable && onUpload && onUpload(e.loaded / e.total);
    x.onload = () => {
      let j = {};
      try { j = JSON.parse(x.responseText); } catch { j = { greska: `HTTP ${x.status}` }; }
      if (x.status === 202 && j.posao) resolve(j.posao);
      else reject(Object.assign(new Error(j.greska || `HTTP ${x.status}`), { status: x.status }));
    };
    x.onerror = () => reject(new Error("API nije dostupan. Da li je pokrenut api_server.py?"));
    x.send(form);
  });
}

/** Prati posao dok ne zavrsi; onTick(stanje) se poziva pri svakoj provjeri. signal.aborted prekida cekanje. */
export async function waitJob(id, onTick, signal) {
  for (;;) {
    if (signal?.aborted) throw Object.assign(new Error("Čekanje je prekinuto."), { aborted: true });
    const s = await getJSON(`/api/poslovi/${id}`);
    onTick && onTick(s);
    if (s.stanje === "gotovo") return s.rezultat;
    if (s.stanje === "greska") throw new Error(s.greska);
    await new Promise((r) => setTimeout(r, 1200));
  }
}

export const png = (b64) => (b64 ? `data:image/png;base64,${b64}` : undefined);

export function download(name, data, type = "application/json") {
  const blob = data instanceof Blob ? data : new Blob([data], { type });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export function downloadB64(name, b64) {
  const bin = atob(b64), u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  download(name, new Blob([u], { type: "image/png" }));
}

/** Decimalni zarez, kao u radu i dizajn sistemu. */
export const broj = (v, d = 2) => (v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(d).replace(".", ","));
export const posto = (v, d = 1) => (v == null ? "—" : `${broj(v * 100, d)}%`);
export const mmss = (s) => { s = Math.max(0, Math.round(s || 0)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
export const velicina = (b) => (b > 1e6 ? `${broj(b / 1e6, 1)} MB` : `${Math.max(1, Math.round(b / 1e3))} kB`);
