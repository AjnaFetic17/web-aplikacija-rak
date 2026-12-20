"""
Podizanje plafona detekcije pluca: vise kandidata iz faze 1 + ansambl faze 2.

Analiza promasaja fpr3d_v1 na testu (205 LUNA16 nodula, 2026-09-30): 19 nodula (9.3%) detektor
nikad ne predlozi kao kandidata (komponente vjerovatnoce > 0.2), 14 od njih su 6-10 mm. Pri 8 FP/sken
faza 2 izgubi jos samo 2 nodula - plafon osjetljivosti (0.907) postavlja faza 1, ne faza 2.

  maps   (GPU) za svaki val/test sken: detektori v2 i v3, svaki identitet + flip lijevo-desno, u JEDNOM
         prolazu kroz prozore. Iz 6 mapa (v2, v2+flip, v3, v3+flip, v2+v3, sve 4) kandidati su
         komponente (prag 0.2, isto kao do sada) + lokalni maksimumi (>= 0.02, top 200 po skenu).
         Svaku jedinstvenu tacku ocijeni svaki model faze 2 (TTA 4 flipa) dok je volumen u RAM-u.
  select (CPU) na VALIDACIJI bira mapu, prag lokalnih maksimuma, podskup modela faze 2 i NMS radijus
         (kriterij unaprijed: CPM LUNA16); test se racuna JEDNOM; pragovi radnih tacaka sa validacije;
         bootstrap 10000 po pacijentu; upareno protiv fpr3d_v1 (isti skenovi).

  python -B recall_3d.py maps --split val
  python -B recall_3d.py maps --split test
  python -B recall_3d.py select
"""
import sys, json, time, argparse, itertools
from pathlib import Path
import numpy as np
import torch
from scipy import ndimage

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
import train_lidc_3d as T      # noqa: E402
import rescore_3d as RS        # noqa: E402
import fpr_3d as FP            # noqa: E402

OUT = Path("runs/recall3d")
DETS = {"v2": "runs/det3d_v2/best.pth", "v3": "runs/det3d_v3/best.pth"}
FPRS = {"c48": "runs/fpr3d_v1/best.pth", "c32": "runs/fpr3d_c32/best.pth", "c56": "runs/fpr3d_c56/best.pth",
        "c32s3": "runs/fpr3d_c32s3/best.pth"}
# 01.10. 00:40: c56 prekinut na ep14 (val CPM 0.29; c32 je na ep10 imao 0.73, c48 0.53; ~4 h do kraja) i
# preimenovan u runs/fpr3d_c56_prekinut -> umjesto njega drugi 32 mm model (seed 3). Odluka samo na validaciji.
PAUZA = OUT / "PAUZA"   # maps ceka dok postoji (lanac se ne mijenja dok radi; zamjenski model se trenira prije)
CFGS = {"v2": [("v2", 0)], "v2f": [("v2", 0), ("v2", 1)], "v3": [("v3", 0)], "v3f": [("v3", 0), ("v3", 1)],
        "v2v3": [("v2", 0), ("v3", 0)], "sve4": [("v2", 0), ("v2", 1), ("v3", 0), ("v3", 1)]}
PEAK_LO, PEAK_TOP = 0.02, 200
PEAK_THR = [None, 0.5, 0.2, 0.1, 0.05, 0.02]        # None = samo komponente (kao fpr3d_v1)
NMS = [0, 3, 5, 8]                                  # mm; 0 = bez NMS
MODES = ("luna16", "all")


# ---------------------------------------------------------------- faza 1: mape i kandidati
@torch.no_grad()
def predict_passes(nets, v, dev, stride=64, bs=2):
    """Isto sto i RS.predict32 (identitet), plus flip po X, za vise detektora u jednom prolazu.
    Vraca {(ime, flip): mapa float32} u obliku ulaznog volumena."""
    shp = v.shape; P = T.P
    pad = [max(0, P - s) for s in shp]
    x = T.window(np.pad(np.asarray(v), [(0, p) for p in pad], constant_values=-1024))
    S = x.shape
    starts = [sorted(set(list(range(0, S[d] - P + 1, stride)) + [S[d] - P])) for d in range(3)]
    boxes = [(a, b, c) for a in starts[0] for b in starts[1] for c in starts[2]]
    acc = {(m, f): torch.zeros(S) for m in nets for f in (0, 1)}
    wsum = torch.zeros(S); w = T.gauss(); wd = w.to(dev)
    xt = torch.from_numpy(x)
    for i in range(0, len(boxes), bs):
        bb = boxes[i:i + bs]
        X = torch.stack([xt[a:a + P, b:b + P, c:c + P] for a, b, c in bb])[:, None].to(dev)
        for m, net in nets.items():
            p0 = torch.sigmoid(net(X).float())[:, 0] * wd
            p1 = torch.sigmoid(net(X.flip(4)).float()).flip(4)[:, 0] * wd
            for f, pr in ((0, p0.cpu()), (1, p1.cpu())):
                for (a, b, c), p in zip(bb, pr):
                    acc[(m, f)][a:a + P, b:b + P, c:c + P] += p
        for a, b, c in bb:
            wsum[a:a + P, b:b + P, c:c + P] += w
    ws = wsum.clamp_min(1e-6)
    return {k: (t / ws).numpy()[:shp[0], :shp[1], :shp[2]] for k, t in acc.items()}


def peaks(prob, lo=PEAK_LO, top=PEAK_TOP):
    """Lokalni maksimumi (susjedstvo 5^3 = 5 mm) iznad lo. Mali/slabi noduli cesto ne predju prag 0.2
    ili se stope sa krvnim sudom u jednu komponentu ciji centar nije na noduli."""
    mf = ndimage.maximum_filter(prob, size=5, mode="constant")
    zz, yy, xx = np.nonzero((prob == mf) & (prob >= lo))
    val = prob[zz, yy, xx]; o = np.argsort(-val)[:top]
    return [{"max": float(val[i]), "mean": float(val[i]), "sum": float(val[i]), "z": float(zz[i]), "y": float(yy[i]),
             "x": float(xx[i]), "vox": 1} for i in o]


def scan_record(maps, cfgs=CFGS):
    """Jedinstvene tacke i, za svaku mapu, lista [indeks tacke, izvor 0=komponenta 1=maksimum, max, mean, sum, vox]."""
    pts, key, cfg = [], {}, {}
    for name, parts in cfgs.items():
        if not all(p in maps for p in parts):
            continue
        prob = sum(maps[p] for p in parts) / len(parts)
        lst = []
        for src, cs in ((0, RS.cands_multi(prob)), (1, peaks(prob))):
            for c in cs:
                k = (int(round(c["z"])), int(round(c["y"])), int(round(c["x"])))
                if k not in key:
                    key[k] = len(pts); pts.append([round(c["z"], 2), round(c["y"], 2), round(c["x"], 2)])
                lst.append([key[k], src, round(c["max"], 6), round(c["mean"], 6), round(c["sum"], 4), c["vox"]])
        cfg[name] = lst
    return {"pts": pts, "cfg": cfg}


@torch.no_grad()
def fpr_scores(fnets, vol, pts, dev, bs=64):
    """Logit faze 2 za svaku tacku, svaki model (kocka iz RAM-a), TTA kao FP.score_items."""
    out = {}
    for name, (net, cube) in fnets.items():
        res = []
        for i in range(0, len(pts), bs):
            X = np.stack([T.window(T.crop(vol, p, size=cube, fill=-1024)) for p in pts[i:i + bs]])
            X = torch.from_numpy(X)[:, None].float().to(dev)
            lg = (net(X) + net(X.flip(4)) + net(X.flip(3)) + net(X.flip(2))) / 4
            res.append(lg.float().cpu())
        out[name] = [round(float(v), 6) for v in torch.cat(res).numpy()] if res else []
    return out


def cmd_maps(a):
    while PAUZA.exists():
        time.sleep(60)
    OUT.mkdir(parents=True, exist_ok=True); dev = torch.device(a.device)
    nets = {}
    for m, p in DETS.items():
        if Path(p).exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            n = T.UNet3D(); n.load_state_dict(ck["model"]); nets[m] = n.to(dev).eval()
            print(f"[DET] {m}: {p} (epoha {ck['epoch']})")
    fnets = {}
    for m, p in FPRS.items():
        if Path(p).exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            n = FP.FPRNet(); n.load_state_dict(ck["model"]); fnets[m] = (n.to(dev).eval(), ck.get("cube", 48))
            print(f"[FPR] {m}: {p} (kocka {ck.get('cube', 48)} mm, epoha {ck['epoch']}, val CPM {ck.get('val_cpm', 0):.4f})")
    sys.stdout.flush()
    split = torch.load(DETS["v2"], map_location="cpu", weights_only=False)["split"]
    names = split[a.split][:a.limit] if a.limit else split[a.split]
    f = OUT / f"cands_{a.split}.json"
    recs = json.loads(f.read_text()) if f.exists() else {}
    ref = json.loads((Path("runs/det3d_v2") / f"cands32_{a.split}.json").read_text())   # provjera identiteta
    t0 = time.time(); done = 0
    for i, s in enumerate(names):
        if s in recs:
            continue
        vol = np.load(T.ISO / "vol" / f"{s}.npy")
        maps = predict_passes(nets, vol, dev)
        r = scan_record(maps)
        r["fpr"] = fpr_scores(fnets, vol, r["pts"], dev)
        # provjera: komponente iz v2 identiteta = cands32 iz rescore_3d (isti model, ista funkcija)
        nref = len(ref.get(s, [])); nnew = sum(1 for e in r["cfg"].get("v2", []) if e[1] == 0)
        r["check_v2_components"] = [nnew, nref]
        if nnew != nref:
            print(f"  UPOZORENJE {s}: v2 komponenti {nnew}, a cands32 ima {nref}")
        recs[s] = r; done += 1
        if done % 10 == 0 or i == len(names) - 1:
            f.write_text(json.dumps(recs))
            el = time.time() - t0
            print(f"  {a.split} {i + 1}/{len(names)} | {el / done:.0f}s/sken | tacaka {len(r['pts'])}"); sys.stdout.flush()
    f.write_text(json.dumps(recs))
    print("MAPS GOTOV", a.split, len(recs))


# ---------------------------------------------------------------- izbor na validaciji, test jednom
def matched(recs, nods, names):
    """Za svaku tacku jednom: (vrsta, id nodule) po nacinu luna16 i all + broj ciljeva po skenu."""
    out = {}
    for s in names:
        pts = recs[s]["pts"]; sn = nods[nods.scan == s]
        cs = [(0.0, p[0], p[1], p[2], 1) for p in pts]
        out[s] = {m: T.match(cs, sn, 1.0, 1.0, m) for m in MODES}
    return out


def rank_points(r, cfg, thr, fset, nms):
    """Konacni kandidati jednog skena za postavku (mapa, prag maksimuma, modeli faze 2, NMS):
    indeksi tacaka i skor (prosjek logita), sortirano opadajuce. Istu funkciju zove klinicka skripta."""
    idx = list(dict.fromkeys(e[0] for e in r["cfg"][cfg] if e[1] == 0 or (thr is not None and e[2] >= thr)))
    if not idx:
        return np.zeros(0, int), np.zeros(0)
    sc = np.mean([np.asarray(r["fpr"][m])[idx] for m in fset], axis=0)
    order = np.argsort(-sc)
    idx = np.asarray(idx)[order]; sc = sc[order]
    if nms > 0 and len(idx) > 1:
        P = np.asarray(r["pts"], float)[idx]
        keep = []
        for j in range(len(idx)):
            if not keep or np.min(np.linalg.norm(P[keep] - P[j], axis=1)) > nms:
                keep.append(j)
        idx, sc = idx[keep], sc[keep]
    return idx, sc


def build_per(recs, mt, names, cfg, thr, fset, nms, mode):
    """per-scan lista za T.froc: ([(skor, vrsta, id)], broj ciljeva) + indeksi zadrzanih tacaka."""
    per, kept_all = [], []
    for s in names:
        idx, sc = rank_points(recs[s], cfg, thr, fset, nms)
        ms, nt = mt[s][mode]
        per.append(([(float(v), ms[i][1], ms[i][2]) for i, v in zip(idx, sc)], nt))
        kept_all.append(list(map(int, idx)))
    return per, kept_all


def ceiling(per):
    det, tot = set(), 0
    for si, (ms, nt) in enumerate(per):
        tot += nt
        det |= {(si, nid) for _, k, nid in ms if k == "tp"}
    return len(det) / max(1, tot)


def cmd_select(a):
    scans, nods = T.load_iso(); pid_of = dict(zip(scans.scan, scans.patient_id))
    split = torch.load(DETS["v2"], map_location="cpu", weights_only=False)["split"]
    rv = json.loads((OUT / "cands_val.json").read_text()); rt = json.loads((OUT / "cands_test.json").read_text())
    vn, tn = split["val"], split["test"]
    assert all(s in rv for s in vn) and all(s in rt for s in tn), "maps nije zavrsen za sve skenove"
    mv, mtt = matched(rv, nods, vn), matched(rt, nods, tn)
    cfgs = [c for c in CFGS if c in rv[vn[0]]["cfg"]]
    fnames = [m for m in FPRS if m in rv[vn[0]]["fpr"]]
    fsets = [list(c) for k in range(1, len(fnames) + 1) for c in itertools.combinations(fnames, k)]
    print(f"[SELECT] mape {cfgs} | modeli faze 2 {fnames} | kombinacija "
          f"{len(cfgs) * len(PEAK_THR) * len(fsets) * len(NMS)}"); sys.stdout.flush()
    rows = []
    for cfg, thr, fs, nms in itertools.product(cfgs, PEAK_THR, fsets, NMS):
        pv, _ = build_per(rv, mv, vn, cfg, thr, fs, nms, "luna16")
        r = T.froc(pv)
        rows.append({"cfg": cfg, "peak_thr": thr, "fpr": "+".join(fs), "nms": nms, "cpm": r["cpm"],
                     "sens@1": r[1], "sens@4": r[4], "sens@8": r[8], "ceiling": ceiling(pv)})
    rows.sort(key=lambda d: -d["cpm"])
    (OUT / "select_val.json").write_text(json.dumps(rows, indent=1))
    b = rows[0]
    print("[VAL] top 5 po CPM LUNA16:"); [print("   ", d) for d in rows[:5]]
    base = [d for d in rows if d["cfg"] == "v2" and d["peak_thr"] is None and d["fpr"] == "c48" and d["nms"] == 0]
    if base:
        print("[VAL] fpr3d_v1 postavka (v2, komponente, c48, bez NMS):", base[0])
    cfg, thr, fs, nms = b["cfg"], b["peak_thr"], b["fpr"].split("+"), b["nms"]
    vpl, _ = build_per(rv, mv, vn, cfg, thr, fs, nms, "luna16"); vpa, _ = build_per(rv, mv, vn, cfg, thr, fs, nms, "all")
    thr_op = {f"fp{f}_{m}": T.op_threshold(p, f) for f in (1, 4, 8) for m, p in (("luna16", vpl), ("all", vpa))}
    # ---- test, jednom
    pl, kept = build_per(rt, mtt, tn, cfg, thr, fs, nms, "luna16"); pa, _ = build_per(rt, mtt, tn, cfg, thr, fs, nms, "all")
    pids = [pid_of[s] for s in tn]
    n_nod = nods.groupby("scan").size(); clean = [i for i, s in enumerate(tn) if n_nod.get(s, 0) == 0]
    tab = scans.set_index("scan").loc[tn]; thin = [i for i, s in enumerate(tn) if tab.loc[s, "slice_thickness"] <= 2.5]
    d1 = json.loads(Path("runs/fpr3d_v1/per_scan_test.json").read_text())
    assert [sc["scan"] for sc in d1["scans"]] == list(tn)
    p1 = [([(c[0], c[1], c[2]) for c in sc["cands"]], sc["n_targets_luna16"]) for sc in d1["scans"]]
    both = [(pl[i], p1[i]) for i in range(len(tn))]

    def pair(bb):
        n, o = T.froc([x[0] for x in bb]), T.froc([x[1] for x in bb])
        return {"cpm": n["cpm"] - o["cpm"], "sens@1": n[1] - o[1], "sens@4": n[4] - o[4], "sens@8": n[8] - o[8]}
    res = {"izbor(val)": b, "kriterij": "CPM LUNA16 na validaciji (unaprijed zadan)",
           "val_fpr3d_v1_postavka": base[0] if base else None, "thr(val)": thr_op, "scans": len(tn),
           "patients": len(set(pids)), "clean_scans(no annotated nodule)": len(clean),
           "bootstrap": "10000, klaster = pacijent",
           "luna16": T.froc(pl), "all_lidc_nodules": T.froc(pa), "luna16_like(thickness<=2.5mm)": T.froc([pl[i] for i in thin]),
           "ceiling_luna16(test)": ceiling(pl), "ceiling_luna16_fpr3d_v1(test)": ceiling(p1),
           "luna16_ci95": T.boot(pl, pids, T.froc_small), "all_lidc_ci95": T.boot(pa, pids, T.froc_small),
           "paired_vs_fpr3d_v1(novo - staro)": {"point": pair(both), **T.boot(both, pids, pair)}}
    op = {}
    for name, per in (("luna16", pl), ("all", pa)):
        for f in (1, 4, 8):
            t = thr_op[f"fp{f}_{name}"]; sens, fpr = T.at_threshold(per, t)
            ci = T.boot(per, pids, lambda pp, t=t: dict(zip(("sens", "fp_per_scan"), T.at_threshold(pp, t))))
            op[f"{name}@val_thr_{f}FP"] = {"thr": t, "sens": sens, "sens_ci95": ci["sens"], "fp_per_scan": fpr,
                                           "fp_per_scan_ci95": ci["fp_per_scan"],
                                           "fp_per_clean_scan": T.at_threshold([per[i] for i in clean], t)[1] if clean else None}
    res["operating_points(thr from val)"] = op
    print(json.dumps(res, indent=1, default=str))
    (OUT / "eval_test.json").write_text(json.dumps(res, indent=1, default=str))
    per_scan = []
    for i, s in enumerate(tn):
        ms_l, ms_a = pl[i][0], pa[i][0]; P = rt[s]["pts"]
        per_scan.append({"scan": s, "patient": pid_of[s], "n_nodules": int(n_nod.get(s, 0)), "n_targets_luna16": pl[i][1],
                         "n_targets_all": pa[i][1],
                         "cands": [[round(ms_l[j][0], 6), ms_l[j][1], ms_l[j][2], ms_a[j][1], ms_a[j][2],
                                    P[k][0], P[k][1], P[k][2]] for j, k in enumerate(kept[i])]})
    (OUT / "per_scan_test.json").write_text(json.dumps(
        {"score": f"prosjek logita faze 2 ({b['fpr']}) na kandidatima mape {cfg}, maksimumi >= {thr}, NMS {nms} mm",
         "fields": ["score", "kind_luna16", "nodule_luna16", "kind_all", "nodule_all", "z", "y", "x"],
         "scans": per_scan}))
    print("SELECT GOTOV")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["maps", "select"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="samo prvih N skenova (test skripte)")
    a = ap.parse_args()
    {"maps": cmd_maps, "select": cmd_select}[a.cmd](a)
