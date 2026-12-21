// Oznaka pacijentkinje za snimak: P_xxxxx iz DICOM PatientID / PatientName ili iz imena fajla,
// inace cijeli PatientID; null ako je nema (npr. PNG bez oznake u imenu). Ista pravila kao server
// (api_server.pacijentkinja), koji provjerava ponovo.

const TAGS = { "0010,0020": "id", "0010,0010": "ime" };

function citajZaglavlje(buf) {
  const v = new DataView(buf), b = new Uint8Array(buf), out = {};
  const dec = new TextDecoder("latin1");
  let p = 0;
  if (b.length > 132 && dec.decode(b.subarray(128, 132)) === "DICM") p = 132;
  const hex = (n) => n.toString(16).padStart(4, "0");
  while (p + 8 <= b.length) {
    const g = v.getUint16(p, true), e = v.getUint16(p + 2, true);
    if (g > 0x0010 && g !== 0x0002 && g !== 0x0008) break;          // PatientID je u grupi 0010
    const vr = dec.decode(b.subarray(p + 4, p + 6));
    let len, start;
    if (/^[A-Z]{2}$/.test(vr)) {                                     // eksplicitni VR
      if (["OB", "OW", "OF", "SQ", "UT", "UN"].includes(vr)) { len = v.getUint32(p + 8, true); start = p + 12; }
      else { len = v.getUint16(p + 6, true); start = p + 8; }
    } else { len = v.getUint32(p + 4, true); start = p + 8; }        // implicitni VR
    if (len === 0xffffffff || start + len > b.length) break;
    const k = `${hex(g)},${hex(e)}`;
    if (TAGS[k]) out[TAGS[k]] = dec.decode(b.subarray(start, start + len)).replace(/\0/g, "").trim();
    p = start + len;
  }
  return out;
}

export async function oznakaPacijentkinje(file) {
  const kand = [file.name];
  let pid = "";
  if (file.name.toLowerCase().endsWith(".dcm")) {
    try {
      const z = citajZaglavlje(await file.slice(0, 262144).arrayBuffer());
      pid = z.id || "";
      kand.unshift(z.id || "", z.ime || "");
    } catch { /* nije citljiv: odlucuje server */ }
  }
  for (const k of kand) {
    const m = (k || "").match(/P_\d{3,}/);
    if (m) return m[0];
  }
  return pid || null;
}
