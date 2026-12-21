import React, { useEffect, useState } from "react";
import { AppHeader } from "./ds/index.js";
import { getJSON } from "./api.js";
import DojkaScreen from "./screens/DojkaScreen.jsx";
import PlucaScreen from "./screens/PlucaScreen.jsx";

function initialDomain() {
  const h = window.location.hash.replace("#", "");
  return h === "pluca" ? "pluca" : "dojka";
}

export default function App() {
  const [domain, setDomain] = useState(initialDomain);
  const [health, setHealth] = useState(null);
  const [apiState, setApiState] = useState("loading");
  const [modeli, setModeli] = useState(null);

  useEffect(() => {
    let alive = true;
    const poll = () => getJSON("/api/health")
      .then((h) => { if (alive) { setHealth(h); setApiState("ok"); } })
      .catch(() => alive && setApiState("offline"));
    poll();
    const t = setInterval(poll, 15000);
    return () => { alive = false; clearInterval(t); };
  }, []);

  useEffect(() => {
    if (apiState === "ok" && !modeli) getJSON("/api/modeli").then(setModeli).catch(() => {});
  }, [apiState, modeli]);

  function pick(d) { setDomain(d); window.location.hash = d; }

  return (
    <div className="scr">
      <AppHeader domain={domain} onDomain={pick} apiState={apiState}
        device={{ cuda: "GPU", mps: "Apple GPU" }[health?.uredjaj] || "CPU"} />
      {/* Oba ekrana ostaju ucitana i samo se sakrivaju: promjena taba ne smije izgubiti dodane
          fajlove, postavke, analizu u toku ni rezultat (display: contents ne mijenja raspored). */}
      <div style={{ display: domain === "dojka" ? "contents" : "none" }}>
        <DojkaScreen health={health} modeli={modeli} apiState={apiState} />
      </div>
      <div style={{ display: domain === "pluca" ? "contents" : "none" }}>
        <PlucaScreen health={health} modeli={modeli} apiState={apiState} />
      </div>
    </div>
  );
}
