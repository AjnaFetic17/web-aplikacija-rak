"""
Ponovno bodovanje 3D kandidata (bez novog treninga).

Problem: predict_volume je cuvao vjerovatnocu kao float16, a skor kandidata je bio
maksimum u komponenti. Siguran kandidat tako dobije tacno 1.0 — mnogo TP i FP ima isti
skor, pa se pri malom broju FP po skenu ne mogu razdvojiti (osjetljivost pri 1/8 FP = 0,
a epoha 80 je imala 0 za sve do 1 FP/sken iako pri 2 FP ima 0.69).

Ovdje: vjerovatnoca u float32 i vise kandidatskih skorova po komponenti:
  max   - maksimalna vjerovatnoca (kao do sada, ali float32)
  mean  - prosjecna vjerovatnoca u komponenti
  sum   - zbir vjerovatnoca (~ "masa" nalaza; veci i sigurniji nalazi rastu)
Skor se bira na VALIDACIJI (CPM LUNA16), operativni pragovi takodje sa validacije, pa se
tek onda jednom primijeni na test. Bootstrap 10000 po pacijentu kao u train_lidc_3d.py.

  python -B rescore_3d.py --out runs/det3d_v2
"""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
import train_lidc_3d as T   # noqa: E402

SCORES = ("max", "mean", "sum")


@torch.no_grad()
def predict32(model, name, dev, stride=64, bs=2):
    """Isto kao T.predict_volume, ali vraca float32 (bez saturacije na 1.0)."""
    v = np.load(T.ISO / "vol" / f"{name}.npy", mmap_mode="r")
    shp = v.shape; P = T.P
    pad = [max(0, P - s) for s in shp]
    x = T.window(np.pad(np.asarray(v), [(0, p) for p in pad], constant_values=-1024))
    S = x.shape
    starts = [sorted(set(list(range(0, S[d] - P + 1, stride)) + [S[d] - P])) for d in range(3)]
    boxes = [(a, b, c) for a in starts[0] for b in starts[1] for c in starts[2]]
    acc = torch.zeros(S); wsum = torch.zeros(S); w = T.gauss()
    xt = torch.from_numpy(x)
    for i in range(0, len(boxes), bs):
        bb = boxes[i:i + bs]
        X = torch.stack([xt[a:a + P, b:b + P, c:c + P] for a, b, c in bb])[:, None].to(dev)
        pr = torch.sigmoid(model(X).float())[:, 0].cpu() * w
        for (a, b, c), p in zip(bb, pr):
            acc[a:a + P, b:b + P, c:c + P] += p; wsum[a:a + P, b:b + P, c:c + P] += w
    return (acc / wsum.clamp_min(1e-6)).numpy()[:shp[0], :shp[1], :shp[2]]


def cands_multi(prob, lo=0.2, min_vox=3):
    from scipy import ndimage
    lab, n = ndimage.label(prob > lo, structure=np.ones((3, 3, 3)))
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    mx = ndimage.maximum(prob, lab, idx); mn = ndimage.mean(prob, lab, idx); sm = ndimage.sum(prob, lab, idx)
    cnt = ndimage.sum(np.ones_like(lab, np.uint8), lab, idx)
    com = ndimage.center_of_mass(prob, lab, idx); boxes = ndimage.find_objects(lab)
    kept = []
    for i in np.argsort(-cnt):          # spajanje fragmenata kao u train_lidc_det.candidates
        c = com[i]
        if not any(all(boxes[k][d].start - 2 <= c[d] < boxes[k][d].stop + 2 for d in range(3)) for k in kept):
            kept.append(i)
    return [{"max": float(mx[i]), "mean": float(mn[i]), "sum": float(sm[i]), "z": com[i][0], "y": com[i][1],
             "x": com[i][2], "vox": int(cnt[i])} for i in kept if cnt[i] >= min_vox]


def per_for(cands, nods, names, score, mode):
    out = []
    for s in names:
        cs = [(c[score], c["z"], c["y"], c["x"], c["vox"]) for c in cands[s]]
        out.append(T.match(cs, nods[nods.scan == s], 1.0, 1.0, mode))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/det3d_v2")
    ap.add_argument("--ckpt", default="best.pth")
    a = ap.parse_args()
    out = Path(a.out); dev = torch.device("cuda")
    ck = torch.load(out / a.ckpt, map_location="cpu", weights_only=False)
    model = T.UNet3D(); model.load_state_dict(ck["model"]); model.to(dev).eval()
    scans, nods = T.load_iso(); pid_of = dict(zip(scans.scan, scans.patient_id))
    split = ck["split"]
    cache = {}
    for sp in ("val", "test"):
        f = out / f"cands32_{sp}.json"
        if f.exists():
            cache[sp] = json.loads(f.read_text()); continue
        t0 = time.time(); cc = {}
        for i, s in enumerate(split[sp]):
            cc[s] = cands_multi(predict32(model, s, dev))
            if (i + 1) % 25 == 0:
                print(f"  {sp} {i + 1}/{len(split[sp])} {time.time() - t0:.0f}s"); sys.stdout.flush()
        f.write_text(json.dumps(cc)); cache[sp] = cc
    vn, tn = split["val"], split["test"]
    # izbor skora na validaciji
    val = {sc: {m: T.froc(per_for(cache["val"], nods, vn, sc, m)) for m in ("luna16", "all")} for sc in SCORES}
    best = max(SCORES, key=lambda sc: val[sc]["luna16"]["cpm"])
    print("[VAL] CPM LUNA16 po skoru:", {sc: round(val[sc]["luna16"]["cpm"], 4) for sc in SCORES}, "-> izabran", best)
    vl, va = per_for(cache["val"], nods, vn, best, "luna16"), per_for(cache["val"], nods, vn, best, "all")
    thr = {"fp1_luna16": T.op_threshold(vl, 1), "fp4_luna16": T.op_threshold(vl, 4),
           "fp1_all": T.op_threshold(va, 1), "fp4_all": T.op_threshold(va, 4)}
    # test, jednom
    pl, pa = per_for(cache["test"], nods, tn, best, "luna16"), per_for(cache["test"], nods, tn, best, "all")
    pids = [pid_of[s] for s in tn]
    n_nod = nods.groupby("scan").size(); clean = [i for i, s in enumerate(tn) if n_nod.get(s, 0) == 0]
    tab = scans.set_index("scan").loc[tn]; thin = [i for i, s in enumerate(tn) if tab.loc[s, "slice_thickness"] <= 2.5]
    ps = {k: {pid_of[s] for s in v} for k, v in split.items()}
    res = {"checkpoint": a.ckpt, "epoch": ck["epoch"], "score(val)": best, "val_by_score": val,
           "thr(val)": thr, "scans": len(tn), "patients": len(set(pids)),
           "leakage_patients": {"train&val": len(ps["train"] & ps["val"]), "train&test": len(ps["train"] & ps["test"]),
                                "val&test": len(ps["val"] & ps["test"])},
           "clean_scans(no annotated nodule)": len(clean), "bootstrap": "10000, klaster = pacijent",
           "luna16": T.froc(pl), "all_lidc_nodules": T.froc(pa),
           "luna16_like(thickness<=2.5mm)": T.froc([pl[i] for i in thin]),
           "luna16_ci95": T.boot(pl, pids, T.froc_small), "all_lidc_ci95": T.boot(pa, pids, T.froc_small)}
    op = {}
    for name, per in (("luna16", pl), ("all", pa)):
        for f in (1, 4):
            t = thr[f"fp{f}_{name}"]
            sens, fpr = T.at_threshold(per, t)
            ci = T.boot(per, pids, lambda pp, t=t: dict(zip(("sens", "fp_per_scan"), T.at_threshold(pp, t))))
            op[f"{name}@val_thr_{f}FP"] = {"thr": t, "sens": sens, "sens_ci95": ci["sens"], "fp_per_scan": fpr,
                                           "fp_per_scan_ci95": ci["fp_per_scan"],
                                           "fp_per_clean_scan": T.at_threshold([per[i] for i in clean], t)[1] if clean else None}
    res["operating_points(thr from val)"] = op
    print(json.dumps({k: v for k, v in res.items() if k != "val_by_score"}, indent=1, default=str))
    (out / "eval_test_rescored.json").write_text(json.dumps(res, indent=1, default=str))
    per_scan = [{"scan": s, "patient": pid_of[s], "n_nodules": int(n_nod.get(s, 0)), "n_targets_luna16": pl[i][1],
                 "n_targets_all": pa[i][1],
                 "cands": [[round(c[best], 6), pl[i][0][j][1], pl[i][0][j][2], pa[i][0][j][1], pa[i][0][j][2],
                            round(c["z"], 1), round(c["y"], 1), round(c["x"], 1), c["vox"]]
                           for j, c in enumerate(cache["test"][s])]} for i, s in enumerate(tn)]
    (out / "per_scan_test_rescored.json").write_text(json.dumps(
        {"score": best, "fields": ["score", "kind_luna16", "nodule_luna16", "kind_all", "nodule_all", "z", "y", "x", "vox"],
         "scans": per_scan}))
    print("RESCORE GOTOV")


if __name__ == "__main__":
    main()
