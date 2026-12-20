"""
png_recall.py — PNG presjek pluca: vise kandidata da plafon odziva predje 90 % (2026-10-06)
=========================================================================================
Vlasnica: "ako je tacnost manja od 90 odmah popravi". PNG sistem (runs/png_det) je na testu imao plafon
odziva kandidata 0.858 (2.8 kandidata/presjek), pa ni faza 2 ne moze preko toga. Isti lijek kao kod CT-a
(recall3d: plafon 0.907 -> 0.99): vise kandidata iz iste mape + flip, pa faza 2 trenirana NA njima.

Koraci:
  ceiling  : na VAL presjecima (isti kao runs/png_det/slices_val_std.json) mjeri plafon i broj kandidata
             za postavke A..F; bira postavku UNAPRIJED zadanim pravilom (dolje) -> ceiling_val.json
  cands    : kandidati izabrane postavke za train/val/test (+ test varijante) u --out (isti presjeci, isti
             detektor runs/png_det/det_best.pth) -> slices_{split}_{var}.json u formatu train_lidc_png
  dalje    : train_lidc_png.py fpr / eval --out <isti folder>  (faza 2 trenirana na novim kandidatima)
  compare  : upareno novi sistem vs runs/png_det na istim test presjecima (klaster bootstrap po pacijentu)

Pravilo izbora (zadano prije mjerenja): najveci plafon na val uz prosjek <= 30 kandidata/presjek;
razlika plafona < 0.005 -> manje kandidata. Primarni test (jednom): CPM po presjeku i senzitivnost
na pragu fp0.25 i fp1.0 sa val, novi - stari, upareno. Usvaja se za web ako je donja granica CI razlike
CPM > -0.02 i senzitivnost @fp1.0 (tacka) >= stare (poslato sesiji za rad 06.10. prije rezultata).

  python -B png_recall.py ceiling --out D:/Ajna/PNG2026/png_det2
  python -B png_recall.py cands   --out D:/Ajna/PNG2026/png_det2
  python -B train_lidc_png.py fpr  --out D:/Ajna/PNG2026/png_det2
  python -B train_lidc_png.py eval --out D:/Ajna/PNG2026/png_det2
  python -B png_recall.py compare --out D:/Ajna/PNG2026/png_det2
"""
import sys, json, time, argparse, shutil
from pathlib import Path
import numpy as np
import torch

sys.dont_write_bytecode = True
H = Path(__file__).parent
sys.path.insert(0, str(H))
import train_lidc_png as T          # noqa: E402
D = T.D
OLD = H / "runs" / "png_det"

CFGS = {"A_lo0.2": dict(lo=0.2, lmax=None, flip=False),          # sadasnje (referenca)
        "B_lo0.1": dict(lo=0.1, lmax=None, flip=False),
        "C_lo0.05": dict(lo=0.05, lmax=None, flip=False),
        "D_lo0.2+max0.02": dict(lo=0.2, lmax=0.02, flip=False),
        "E_D+flip": dict(lo=0.2, lmax=0.02, flip=True),
        "F_lo0.05+max0.02+flip": dict(lo=0.05, lmax=0.02, flip=True)}


def lmax2d(lg, thr, size=5):
    from scipy import ndimage
    p = 1.0 / (1.0 + np.exp(-lg))
    pk = (lg == ndimage.maximum_filter(lg, size=size)) & (p >= thr)
    ys, xs = np.nonzero(pk)
    return [(float(lg[y, x]), float(y), float(x), 1) for y, x in zip(ys, xs)]


def nms2d(cs, r=5.0):
    keep = []
    for c in sorted(cs, key=lambda c: -c[0]):
        if all((c[1] - k[1]) ** 2 + (c[2] - k[2]) ** 2 > r * r for k in keep):
            keep.append(c)
    return keep


def gen(maps, cfg):
    cs = []
    for m in maps:
        cs += T.cands2d(m, lo=cfg["lo"])
        if cfg["lmax"]:
            cs += lmax2d(m, cfg["lmax"])
    return nms2d(cs) if (cfg["lmax"] or len(maps) > 1) else cs


def maps_for(model, imgs, dev, flip):
    a = T.predict_slices(model, imgs, dev)
    if not flip:
        return [[x] for x in a]
    b = T.predict_slices(model, [np.ascontiguousarray(x[:, ::-1]) for x in imgs], dev)
    return [[x, np.ascontiguousarray(y[:, ::-1])] for x, y in zip(a, b)]


def load_det(dev):
    ck = torch.load(OLD / "det_best.pth", map_location="cpu", weights_only=False)
    m = D.build(); m.load_state_dict(ck["model"]); return m.to(dev).eval(), ck


def cmd_ceiling(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); dev = torch.device(a.device)
    model, _ = load_det(dev)
    vs = json.loads((OLD / "slices_val_std.json").read_text())["slices"]
    res = {k: {"recs": []} for k in CFGS}; t0 = time.time()
    for i in range(0, len(vs), 32):
        chunk = vs[i:i + 32]; imgs = [T.load_slice(v, "std") for v in chunk]
        mp = maps_for(model, imgs, dev, True)
        for v, mm in zip(chunk, mp):
            for k, cfg in CFGS.items():
                cs = gen(mm if cfg["flip"] else mm[:1], cfg)
                res[k]["recs"].append({"n_t": len(v["targets"]), "m": T.match2d(cs, v), "n": len(cs)})
        if i % 320 == 0:
            print(f"  {i}/{len(vs)} ({time.time() - t0:.0f}s)", flush=True)
    summ = {}
    for k, r in res.items():
        f = T.froc_slice(r["recs"])
        summ[k] = {"plafon": f["max_sens"], "kand_po_presjeku": float(np.mean([x["n"] for x in r["recs"]])),
                   "cpm_samo_detektor": f["cpm"], **CFGS[k]}
        print(k, json.dumps(summ[k]), flush=True)
    ok = [k for k, s in summ.items() if s["kand_po_presjeku"] <= 30]
    top = max(summ[k]["plafon"] for k in ok)
    pick = min((k for k in ok if summ[k]["plafon"] >= top - 0.005), key=lambda k: summ[k]["kand_po_presjeku"])
    out_j = {"pravilo": "max plafon na val uz <= 30 kand/presjek; razlika < 0.005 -> manje kandidata",
             "postavke": summ, "izbor(val)": pick, "cfg": CFGS[pick], "val_presjeka": len(vs)}
    (out / "ceiling_val.json").write_text(json.dumps(out_j, indent=1))
    print("IZBOR", pick, json.dumps(summ[pick]))


def cmd_cands(a):
    out = Path(a.out); dev = torch.device(a.device)
    cfg = json.loads((out / "ceiling_val.json").read_text())["cfg"]
    model, ck = load_det(dev)
    shutil.copy2(OLD / "split.json", out / "split.json")
    for sp in ("train", "val", "test"):
        for var in (["std"] if sp != "test" else list(T.EVAL_VARIANTS)):
            f = out / f"slices_{sp}_{var}.json"
            if f.exists():
                continue
            vs = json.loads((OLD / f"slices_{sp}_{var}.json").read_text())["slices"]     # ISTI presjeci kao stari sistem
            recs, t0 = [], time.time()
            for i in range(0, len(vs), 32):
                chunk = vs[i:i + 32]; imgs = [T.load_slice(v, var) for v in chunk]
                for v, mm in zip(chunk, maps_for(model, imgs, dev, cfg["flip"])):
                    cs = gen(mm, cfg)
                    recs.append({"scan": v["scan"], "z": v["z"], "n_t": len(v["targets"]), "m": T.match2d(cs, v), "cands": cs})
            f.write_text(json.dumps({"slices": vs, "recs": recs, "cand_cfg": cfg}))
            fr = T.froc_slice(recs)
            print(f"  {sp} {var}: {len(vs)} presjeka, {time.time() - t0:.0f}s, plafon {fr['max_sens']:.4f}, "
                  f"kand/presjek {np.mean([len(r['cands']) for r in recs]):.1f}", flush=True)
    for sp in ("val", "test"):                                  # reference det_v1 (iste kao u starom sistemu)
        for var in ("hu", "std"):
            src = OLD / f"slices_{sp}_{var}_base.json"
            if src.exists() and not (out / src.name).exists():
                shutil.copy2(src, out / src.name)
    print("CANDS PNG2 GOTOV, det epoha", ck["epoch"])


def val_records(sysdir, dev):
    """Skorovi konacnog sistema (izbor detektor/faza 2 iz eval_test.json) na VAL presjecima -> per_slice_val.json."""
    f = sysdir / "per_slice_val.json"
    if f.exists():
        return json.loads(f.read_text())
    pick = json.loads((sysdir / "eval_test.json").read_text())["izbor(val)"]
    d = json.loads((sysdir / "slices_val_std.json").read_text())
    sc = [[c[0] for c in r["cands"]] for r in d["recs"]]
    if pick == "faza2":
        fm = T.build_fpr(); fm.load_state_dict(torch.load(sysdir / "fpr_best.pth", map_location="cpu", weights_only=False)["model"]); fm.to(dev).eval()
        sc = T.fpr_scores(fm, [T.load_slice(v, "std") for v in d["slices"]], [r["cands"] for r in d["recs"]], dev)
    res = {"score": pick, "fields": ["score", "kind", "nodule", "y", "x", "px"],
           "slices": [{**v, "cands": [[round(float(s_), 5), k, n, round(c[1], 1), round(c[2], 1), c[3]]
                                      for s_, (_, k, n), c in zip(ss, r["m"], r["cands"])]} for v, r, ss in zip(d["slices"], d["recs"], sc)]}
    f.write_text(json.dumps(res)); return res


def thr_for_sens(recs, target=0.90):
    """Najvisi prag sa val pri kojem je osjetljivost >= target (None ako se ne dostize)."""
    best, tot = {}, 0
    for i, r in enumerate(recs):
        tot += r["n_t"]
        for sc, k, nid in r["m"]:
            if k == "tp":
                best[(i, nid)] = max(best.get((i, nid), -np.inf), sc)
    need = int(np.ceil(target * tot))
    if len(best) < need:
        return None
    t = float(sorted(best.values(), reverse=True)[need - 1]) - 1e-6     # at_thr broji sc > thr
    assert T.at_thr(recs, t)[0] >= target
    return t


def cmd_compare(a):
    out = Path(a.out); dev = torch.device(a.device)
    N, O = json.loads((out / "per_slice_test.json").read_text()), json.loads((OLD / "per_slice_test.json").read_text())
    en, eo = json.loads((out / "eval_test.json").read_text()), json.loads((OLD / "eval_test.json").read_text())
    assert [(v["scan"], v["z"]) for v in N["slices"]] == [(v["scan"], v["z"]) for v in O["slices"]], "razliciti presjeci"
    rec = lambda S: [{"n_t": len(v["targets"]), "m": [(c[0], c[1], c[2]) for c in v["cands"]]} for v in S["slices"]]
    rn, ro = rec(N), rec(O)
    pids = [v["patient"] for v in N["slices"]]
    tn, to = en["thr(val)"], eo["thr(val)"]
    # SEKUNDARNO (sesija za rad 06.10.): prag sa val za osjetljivost >= 0.90, bez odluke
    t90 = {}
    for nm, sd in (("novo", out), ("staro", OLD)):
        t90[nm] = thr_for_sens(rec(val_records(sd, dev)))

    def fn(idx):
        A = [rn[i] for i in idx]; B = [ro[i] for i in idx]
        fa, fb = T.froc_slice(A), T.froc_slice(B); o = {"cpm_novo": fa["cpm"], "cpm_staro": fb["cpm"], "diff_cpm": fa["cpm"] - fb["cpm"]}
        for k in ("fp0.25", "fp1.0"):
            sa, _ = T.at_thr(A, tn[k]); sb, _ = T.at_thr(B, to[k]); o[f"sens_{k}_novo"], o[f"sens_{k}_staro"], o[f"diff_sens_{k}"] = sa, sb, sa - sb
        for rt in (0.25, 0.5, 1.0, 2.0):
            o[f"froc{rt}_novo"], o[f"froc{rt}_staro"] = fa[rt], fb[rt]
        o["plafon_novo"], o["plafon_staro"] = fa["max_sens"], fb["max_sens"]
        for nm, R in (("novo", A), ("staro", B)):
            if t90[nm] is not None:
                o[f"sens90_{nm}"], o[f"fp_po_presjeku90_{nm}"] = T.at_thr(R, t90[nm])
        return o
    allix = np.arange(len(rn)); point = fn(allix)
    up = sorted(set(pids)); pa = np.array(pids); of = {p: np.nonzero(pa == p)[0] for p in up}
    rng = np.random.default_rng(0); acc = {}
    for _ in range(10000):
        ix = np.concatenate([of[up[j]] for j in rng.integers(0, len(up), len(up))])
        for k, v in fn(ix).items():
            acc.setdefault(k, []).append(v)
    ci = {k: {"ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], "p_gt0": float(np.mean(np.array(v) > 0))} for k, v in acc.items()}
    res = {"novo": str(out), "staro": str(OLD), "presjeka": len(rn), "pacijenata": len(up), "bootstrap": "10000, klaster = pacijent",
           "point": point, "ci": ci,
           "prag_sens90(val)": t90, "napomena_sens90": "sekundarno, bez odluke; prag = najvisi sa val sens >= 0.90"}
    (out / "cmp_png2_vs_png1.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res["point"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ceiling", "cands", "compare"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"ceiling": cmd_ceiling, "cands": cmd_cands, "compare": cmd_compare}[a.cmd](a)
