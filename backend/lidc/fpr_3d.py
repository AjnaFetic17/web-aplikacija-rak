"""
Faza 2 za pluca: odbacivanje laznih nalaza (false-positive reduction), kao u LUNA16.

Detektor (faza 1, train_lidc_3d.py) nalazi vecinu nodula, ali uz mnogo laznih nalaza
(krvni sudovi, oziljci, rubovi pleure) i ne umije ih rangirati. Faza 2 je mali 3D
klasifikator koji gleda kocku 48 mm oko SVAKOG kandidata i daje vjerovatnocu da je nodula.
Isti princip kao dvofazni CBIS (faza 2 na isjecku oko kandidata), samo u 3D.

Podaci (bez curenja: sve po pacijentu iz istog splita):
  train: kandidati detektora na podskupu train skenova (tezak, realan negativ) +
         centri SVIH nodula iz train skenova (pozitivi, sa pomakom)
  val/test: kandidati iz rescore_3d.py (cands32_val.json / cands32_test.json)
Oznaka kandidata: 1 ako mu je centar unutar poluprecnika bilo koje nodule (nacin "all").
Konacni skor (izbor na VALIDACIJI): samo faza 2, ili prosjek logita faza 1 i 2.
Ocjena: FROC/CPM, pragovi sa validacije, bootstrap 10000 po pacijentu (kao rescore_3d).

  python -B fpr_3d.py cands --det runs/det3d_v2 --n-train 250
  python -B fpr_3d.py train --det runs/det3d_v2 --out runs/fpr3d_v1
  python -B fpr_3d.py eval  --det runs/det3d_v2 --out runs/fpr3d_v1
"""
import sys, json, math, time, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
import train_lidc_3d as T      # noqa: E402
import rescore_3d as RS        # noqa: E402

C = 48            # strana kocke u mm (v1 = 48); --cube za varijante ansambla (32, 56)
CACHE_S = 64      # kes: kocke 64^3 int16 oko svakog kandidata, C + pomak +-3 stane unutra
CACHE_DIR = Path(r"D:\Ajna\LIDC_FPRcache_det3d_v2")
SHARD = 6000      # kocki po fajlu (~3.1 GB): D je FAT32, fajl > 4 GB pada sa "No space left on device"


# ---------------------------------------------------------------- model
class FPRNet(nn.Module):
    """Mali 3D ResNet klasifikator: 48^3 -> 24 -> 12 -> 6 -> 3 -> globalni prosjek -> logit."""

    def __init__(self, ch=(24, 48, 96, 160)):
        super().__init__()
        self.stem = T.Res(1, ch[0])
        self.blocks = nn.Sequential(*[nn.Sequential(T.Res(ch[i - 1] if i else ch[0], ch[i], 2), T.Res(ch[i], ch[i]))
                                      for i in range(len(ch))])
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(ch[-1], 1))

    def forward(self, x):
        y = self.blocks(self.stem(x))
        return self.head(y.mean((2, 3, 4))).squeeze(1)


# ---------------------------------------------------------------- podaci
def label_cands(cands, nods, names):
    """Za svaki kandidat: (scan, z, y, x, det_score, label) — label po nacinu "all"."""
    out = []
    for s in names:
        cs = [(c["max"], c["z"], c["y"], c["x"], c["vox"]) for c in cands.get(s, [])]
        ms, _ = T.match(cs, nods[nods.scan == s], 1.0, 1.0, "all")
        for c, (sc, kind, _) in zip(cands.get(s, []), ms):
            out.append((s, c["z"], c["y"], c["x"], c, 1 if kind == "tp" else 0))
    return out


class CubeCls(torch.utils.data.Dataset):
    """cache = putanja do kesa kocki 64^3 (red i = items[i]); bez kesa kocka se cita iz volumena.
    Kes postoji jer je trening v1 citao 48^3 kocke nasumicno sa HDD-a (~7 h); sadrzaj je isti."""

    def __init__(self, items, train=False, n=None, cache=None, cube=None):
        self.items, self.train = items, train
        self.pos = [i for i, it in enumerate(items) if it[-1] == 1]
        self.neg = [i for i, it in enumerate(items) if it[-1] == 0]
        self.n = n or len(items)
        self.cache_path, self._cache, self.C = cache, None, cube or C   # memmap se otvara u radniku

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        Cs = self.C
        if self.train:
            rng = np.random.default_rng((k * 7919 + int(time.time() * 1e6)) % 2**32)
            i = self.pos[rng.integers(len(self.pos))] if rng.random() < 0.25 else self.neg[rng.integers(len(self.neg))]
        else:
            rng, i = None, k
        s, z, y, x, _, lab = self.items[i]
        if self.cache_path:
            if self._cache is None:
                self._cache = {}
            sh = i // SHARD
            if sh not in self._cache:
                self._cache[sh] = np.load(f"{self.cache_path}_{sh:02d}.npy", mmap_mode="r")
            j = rng.integers(-3, 4, 3) if rng is not None else np.zeros(3, int)
            o = [CACHE_S // 2 - Cs // 2 + int(d) for d in j]
            cube = T.window(self._cache[sh][i % SHARD][o[0]:o[0] + Cs, o[1]:o[1] + Cs, o[2]:o[2] + Cs])
        else:
            c = np.array([z, y, x], float)
            if rng is not None:
                c += rng.uniform(-3, 3, 3)
            v = np.load(T.ISO / "vol" / f"{s}.npy", mmap_mode="r")
            cube = T.window(T.crop(v, c, size=Cs, fill=-1024))
        if rng is not None:
            for ax in range(3):
                if rng.random() < 0.5:
                    cube = np.flip(cube, ax)
            cube = np.rot90(cube, int(rng.integers(4)), (1, 2))
            cube = np.clip(cube * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05), 0, 1)
        return torch.from_numpy(np.ascontiguousarray(cube))[None].float(), torch.tensor(float(lab))


@torch.no_grad()
def score_items(model, items, dev, bs=64, tta=True, cache=None):
    dl = torch.utils.data.DataLoader(CubeCls(items, cache=cache), bs, num_workers=2)
    out = []
    for X, _ in dl:
        X = X.to(dev)
        lg = model(X)
        if tta:
            lg = (lg + model(X.flip(4)) + model(X.flip(3)) + model(X.flip(2))) / 4
        out.append(lg.float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


# ---------------------------------------------------------------- koraci
def cmd_cands(a):
    det = Path(a.det); dev = torch.device("cuda")
    ck = torch.load(det / "best.pth", map_location="cpu", weights_only=False)
    model = T.UNet3D(); model.load_state_dict(ck["model"]); model.to(dev).eval()
    tr = sorted(ck["split"]["train"]); rng = np.random.default_rng(0)
    names = sorted(rng.choice(tr, min(a.n_train, len(tr)), replace=False).tolist())
    f = det / "cands32_train.json"
    cc = json.loads(f.read_text()) if f.exists() else {}
    t0 = time.time()
    for i, s in enumerate(names):
        if s in cc:
            continue
        cc[s] = RS.cands_multi(RS.predict32(model, s, dev))
        if (i + 1) % 25 == 0:
            f.write_text(json.dumps(cc))
            print(f"  train kandidati {i + 1}/{len(names)} {time.time() - t0:.0f}s"); sys.stdout.flush()
    f.write_text(json.dumps(cc)); print("CANDS GOTOV", len(cc))


def build_sets(det, nods, split):
    ct = json.loads((det / "cands32_train.json").read_text())
    cv = json.loads((det / "cands32_val.json").read_text())
    tr_names = sorted(ct)
    train = label_cands(ct, nods, tr_names)
    # pozitivi: centri svih nodula iz SVIH train skenova (ne samo podskupa)
    nd = nods[nods.scan.isin(split["train"]) & (nods.consensus_voxels > 0)]
    train += [(r.scan, r.cz, r.cy, r.cx, None, 1) for r in nd.itertuples()]
    val = label_cands(cv, nods, split["val"])
    return train, val, cv


def combined(det_scores, fpr_logits, how):
    d = np.clip(np.asarray(det_scores, float), 1e-6, 1 - 1e-6)
    dl = np.log(d / (1 - d))
    return fpr_logits if how == "fpr" else (dl + fpr_logits) / 2


def froc_from(items_scores, cands, nods, names, mode="luna16"):
    """items_scores: dict scan -> lista skorova u redoslijedu kandidata."""
    per = []
    for s in names:
        cs = [(sc, c["z"], c["y"], c["x"], c["vox"]) for sc, c in zip(items_scores.get(s, []), cands.get(s, []))]
        per.append(T.match(cs, nods[nods.scan == s], 1.0, 1.0, mode))
    return per


def by_scan(items, scores):
    d = {}
    for it, sc in zip(items, scores):
        d.setdefault(it[0], []).append(float(sc))
    return d


def cmd_cache(a):
    """Kes kocki 64^3 (int16, HU) za trening i validaciju faze 2 + nasumicni negativi (lako tkivo),
    da ansambl faze 2 ne cita kocke nasumicno sa HDD-a. Svaki volumen se ucita jednom."""
    det = Path(a.det); scans, nods = T.load_iso()
    split = torch.load(det / "best.pth", map_location="cpu", weights_only=False)["split"]
    train, val, _ = build_sets(det, nods, split)
    rng = np.random.default_rng(1)
    shape = {r.scan: (r.z, r.y, r.x) for r in scans.itertuples()}
    trn = sorted(split["train"]); nd = nods[nods.scan.isin(trn)]
    rand = []
    while len(rand) < a.rand_neg:
        s = trn[rng.integers(len(trn))]
        c = [int(rng.integers(0, d)) for d in shape[s]]
        sn = nd[nd.scan == s]
        if len(sn) and (np.sqrt((sn.cz - c[0]) ** 2 + (sn.cy - c[1]) ** 2 + (sn.cx - c[2]) ** 2)
                        < sn.diameter_mm / 2 + 10).any():
            continue
        rand.append((s, float(c[0]), float(c[1]), float(c[2]), None, 0))
    train += rand
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for name, items in (("train", train), ("val", val)):
        f = CACHE_DIR / f"{name}_cubes{CACHE_S}"
        nsh = (len(items) + SHARD - 1) // SHARD
        arrs = [np.lib.format.open_memmap(f"{f}_{k:02d}.npy", "w+", np.int16,
                                          (min(SHARD, len(items) - k * SHARD), CACHE_S, CACHE_S, CACHE_S))
                for k in range(nsh)]
        by = {}
        for i, it in enumerate(items):
            by.setdefault(it[0], []).append(i)
        t0 = time.time()
        for k, (s, idx) in enumerate(by.items()):
            v = np.load(T.ISO / "vol" / f"{s}.npy")
            for i in idx:
                arrs[i // SHARD][i % SHARD] = T.crop(v, items[i][1:4], size=CACHE_S, fill=-1024)
            if (k + 1) % 100 == 0:
                print(f"  {name} {k + 1}/{len(by)} skenova {time.time() - t0:.0f}s"); sys.stdout.flush()
        for arr in arrs:
            arr.flush()
        del arrs
        (CACHE_DIR / f"{name}_items.json").write_text(json.dumps([[it[0], it[1], it[2], it[3], it[5]] for it in items]))
        print(f"[CACHE] {name}: {len(items)} kocki (poz {sum(it[5] for it in items)}, nasumicnih neg "
              f"{len(rand) if name == 'train' else 0}) -> {f}"); sys.stdout.flush()
    print("CACHE GOTOV")


def load_cache_items(name, ref=None):
    """Stavke kesa u formatu (s, z, y, x, None, lab); ref = ocekivane stavke (provjera redoslijeda)."""
    it = [(r[0], r[1], r[2], r[3], None, r[4]) for r in json.loads((CACHE_DIR / f"{name}_items.json").read_text())]
    if ref is not None:
        assert len(it) == len(ref) and all(a[0] == b[0] and abs(a[1] - b[1]) < 1e-6 and a[5] == b[5]
                                           for a, b in zip(it, ref)), f"kes {name} ne odgovara kandidatima"
    return it


def cmd_train(a):
    global C
    C = a.cube
    det, out = Path(a.det), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda"); torch.manual_seed(a.seed)
    scans, nods = T.load_iso()
    split = torch.load(det / "best.pth", map_location="cpu", weights_only=False)["split"]
    train, val, cv = build_sets(det, nods, split)
    tcache = vcache = None
    if a.cache:
        train = load_cache_items("train")               # isti kandidati + nasumicni negativi
        load_cache_items("val", ref=val)
        tcache, vcache = str(CACHE_DIR / f"train_cubes{CACHE_S}"), str(CACHE_DIR / f"val_cubes{CACHE_S}")   # + _NN.npy
    print(f"[DATA] kocka {C} mm, seed {a.seed}, kes {'da' if a.cache else 'ne'} | train: {len(train)} "
          f"(poz {sum(i[-1] for i in train)}), val kandidata {len(val)} (poz {sum(i[-1] for i in val)})"); sys.stdout.flush()
    ds = CubeCls(train, train=True, n=a.iters * a.batch_size, cache=tcache)
    dl = torch.utils.data.DataLoader(ds, a.batch_size, num_workers=a.workers, drop_last=True,
                                     persistent_workers=a.workers > 0)
    model = FPRNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * a.iters
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 300) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / steps))))
    best, bad = -1, 0
    for ep in range(1, a.epochs + 1):
        model.train(); tl = 0; t1 = time.time()
        for X, Y in dl:
            X, Y = X.to(dev, non_blocking=True), Y.to(dev)
            loss = F.binary_cross_entropy_with_logits(model(X), Y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        model.eval()
        lg = score_items(model, val, dev, tta=False, cache=vcache)
        sc = by_scan(val, lg)
        r = T.froc(froc_from(sc, cv, nods, split["val"]))
        mark = ""
        if r["cpm"] > best:
            best, bad, mark = r["cpm"], 0, " *"
            torch.save({"model": model.state_dict(), "epoch": ep, "val_cpm": r["cpm"], "cube": C, "seed": a.seed},
                       out / "best.pth")
        else:
            bad += 1
        print(f"ep {ep:3d} loss {tl / len(dl):.4f} | val CPM LUNA16 (samo faza 2) {r['cpm']:.4f} "
              f"sens@1FP {r[1]:.3f} @4FP {r[4]:.3f} | {time.time() - t1:.0f}s{mark}"); sys.stdout.flush()
        if bad >= a.early_stop:
            print("EARLY STOP"); break
    print("FPR TRENING GOTOV, best val CPM", round(best, 4))


def cmd_eval(a):
    global C
    det, out = Path(a.det), Path(a.out); dev = torch.device("cuda")
    scans, nods = T.load_iso(); pid_of = dict(zip(scans.scan, scans.patient_id))
    split = torch.load(det / "best.pth", map_location="cpu", weights_only=False)["split"]
    ck = torch.load(out / "best.pth", map_location="cpu", weights_only=False)
    C = ck.get("cube", 48)                      # v1 checkpoint nema kljuc -> 48
    model = FPRNet(); model.load_state_dict(ck["model"]); model.to(dev).eval()
    cv = json.loads((det / "cands32_val.json").read_text()); ct = json.loads((det / "cands32_test.json").read_text())
    vn, tn = split["val"], split["test"]
    vi = label_cands(cv, nods, vn); ti = label_cands(ct, nods, tn)
    vl, tlg = score_items(model, vi, dev), score_items(model, ti, dev)
    # detektor: skor izabran u rescore_3d (na validaciji)
    rs = json.loads((det / "eval_test_rescored.json").read_text()); dscore = rs["score(val)"]
    vd = [it[4][dscore] for it in vi]; td = [it[4][dscore] for it in ti]
    # izbor kombinacije na VALIDACIJI
    opts = {}
    for how in ("fpr", "avg"):
        if dscore != "max" and how == "avg":
            vd_ = [it[4]["max"] for it in vi]
        else:
            vd_ = vd
        opts[how] = T.froc(froc_from(by_scan(vi, combined(vd_, vl, how)), cv, nods, vn))["cpm"]
    det_only = rs["val_by_score"][dscore]["luna16"]["cpm"]
    how = max(opts, key=opts.get)
    print(f"[VAL] CPM LUNA16: samo detektor {det_only:.4f} | " + " | ".join(f"{k} {v:.4f}" for k, v in opts.items())
          + f" -> izabrano {how}"); sys.stdout.flush()
    use_d = lambda items: [it[4]["max"] if (how == "avg" and dscore != "max") else it[4][dscore] for it in items]
    vsc = by_scan(vi, combined(use_d(vi), vl, how)); tsc = by_scan(ti, combined(use_d(ti), tlg, how))
    vpl, vpa = froc_from(vsc, cv, nods, vn), froc_from(vsc, cv, nods, vn, "all")
    thr = {"fp1_luna16": T.op_threshold(vpl, 1), "fp4_luna16": T.op_threshold(vpl, 4),
           "fp1_all": T.op_threshold(vpa, 1), "fp4_all": T.op_threshold(vpa, 4)}
    pl, pa = froc_from(tsc, ct, nods, tn), froc_from(tsc, ct, nods, tn, "all")
    pids = [pid_of[s] for s in tn]
    n_nod = nods.groupby("scan").size(); clean = [i for i, s in enumerate(tn) if n_nod.get(s, 0) == 0]
    tab = scans.set_index("scan").loc[tn]; thin = [i for i, s in enumerate(tn) if tab.loc[s, "slice_thickness"] <= 2.5]
    res = {"detector": str(det), "fpr_epoch": ck["epoch"], "detector_score(val)": dscore, "combination(val)": how,
           "val_cpm_luna16": {"detector_only": det_only, **opts}, "thr(val)": thr, "scans": len(tn),
           "patients": len(set(pids)), "clean_scans(no annotated nodule)": len(clean),
           "bootstrap": "10000, klaster = pacijent",
           "luna16": T.froc(pl), "all_lidc_nodules": T.froc(pa), "luna16_like(thickness<=2.5mm)": T.froc([pl[i] for i in thin]),
           "luna16_ci95": T.boot(pl, pids, T.froc_small), "all_lidc_ci95": T.boot(pa, pids, T.froc_small)}
    # upareno: faza 1+2 minus samo faza 1 (rescored), CPM, isti skenovi
    d1 = json.loads((det / "per_scan_test_rescored.json").read_text())
    p1 = [(([(c[0], c[1], c[2]) for c in sc["cands"]]), sc["n_targets_luna16"]) for sc in d1["scans"]]
    assert [sc["scan"] for sc in d1["scans"]] == list(tn)
    both = [(pl[i], p1[i]) for i in range(len(tn))]
    res["paired_cpm_luna16(faza1+2 - faza1)"] = {
        "point": T.froc(pl)["cpm"] - T.froc(p1)["cpm"],
        **T.boot(both, pids, lambda bb: {"diff": T.froc([b[0] for b in bb])["cpm"] - T.froc([b[1] for b in bb])["cpm"]})}
    op = {}
    for name, per in (("luna16", pl), ("all", pa)):
        for f in (1, 4):
            t = thr[f"fp{f}_{name}"]; sens, fpr = T.at_threshold(per, t)
            ci = T.boot(per, pids, lambda pp, t=t: dict(zip(("sens", "fp_per_scan"), T.at_threshold(pp, t))))
            op[f"{name}@val_thr_{f}FP"] = {"thr": t, "sens": sens, "sens_ci95": ci["sens"], "fp_per_scan": fpr,
                                           "fp_per_scan_ci95": ci["fp_per_scan"],
                                           "fp_per_clean_scan": T.at_threshold([per[i] for i in clean], t)[1] if clean else None}
    res["operating_points(thr from val)"] = op
    print(json.dumps(res, indent=1, default=str))
    (out / f"eval_test{a.tag}.json").write_text(json.dumps(res, indent=1, default=str))
    per_scan = [{"scan": s, "patient": pid_of[s], "n_nodules": int(n_nod.get(s, 0)), "n_targets_luna16": pl[i][1],
                 "n_targets_all": pa[i][1],
                 "cands": [[round(sc, 6), pl[i][0][j][1], pl[i][0][j][2], pa[i][0][j][1], pa[i][0][j][2],
                            round(c["z"], 1), round(c["y"], 1), round(c["x"], 1), c["vox"]]
                           for j, (sc, c) in enumerate(zip(tsc.get(s, []), ct.get(s, [])))]} for i, s in enumerate(tn)]
    (out / f"per_scan_test{a.tag}.json").write_text(json.dumps(
        {"score": f"{how} (detektor {dscore} + faza 2)",
         "fields": ["score", "kind_luna16", "nodule_luna16", "kind_all", "nodule_all", "z", "y", "x", "vox"],
         "scans": per_scan}))
    print("FPR EVAL GOTOV")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cands", "cache", "train", "eval"])
    ap.add_argument("--det", default="runs/det3d_v2")
    ap.add_argument("--out", default="runs/fpr3d_v1")
    ap.add_argument("--n-train", type=int, default=250)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--early-stop", type=int, default=8)
    ap.add_argument("--tag", default="", help="sufiks izlaza eval-a, npr. _det3d_v3")
    ap.add_argument("--cube", type=int, default=48, help="strana kocke u mm (ansambl: 32, 48, 56)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", action="store_true", help="trening iz kesa (fpr_3d.py cache)")
    ap.add_argument("--rand-neg", type=int, default=5000, help="nasumicni negativi u kesu")
    a = ap.parse_args()
    {"cands": cmd_cands, "cache": cmd_cache, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)
