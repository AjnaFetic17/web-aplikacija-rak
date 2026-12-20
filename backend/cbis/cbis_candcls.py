"""
cbis_candcls.py — klasifikator kandidata faze 1 za mase ("faza 2b") (2026-10-06)
=================================================================================
Vlasnica: mase >= 90 % nadjenih ("ako je tacnost manja od 90 popravi"; klasifikator pomjeren prije H1).
Polaziste (cbis_recall, val): sa vise kandidata (mapa = max od 4 modela faze 1, prag 0.3) faza 1 dodirne
leziju na 95 % slika, ali dodatni kandidati kvare Dice jer faza 2 i na laznim kandidatima nesto oboji.
Lijek kao kod pluca (FPR): poseban klasifikator "lezija / nije lezija" na isjecku SVAKOG kandidata, PRIJE
segmentacije; faza 2 se pusta samo na kandidate koje on propusti.

Koraci (izlaz u --work, podrazumijevano D:/Ajna/CBIS2026_candcls):
  extract   kandidati + isjecci 256 px (isti isjecak kao faza 2, nativna rezolucija):
              train: mapa m0 (jedina koja postoji za train), val/test: max od 4 mape; prag 0.3, do K=15 po masi
              oznaka kandidata = komponenta faze 1 dodiruje masku lezije
  s2        (val/test) faza 2 (stage2_mass_v2, TTA) na svakom kandidatu jednom: vjerovatnoca (float32 512, dijelovi po 3000),
            cls logit, conf -> platno se kasnije slaze za bilo koji podskup kandidata
  train     ResNet34 (ImageNet) na isjeccima train, izbor epohe po val AUC kandidata
  score     vjerovatnoca klasifikatora za val/test kandidate
  select    mreza (K, prag klasifikatora); po postavci S2 statistike kao stage2_eval (platno = max faze 2 preko
            zadrzanih kandidata, klasifikacija iz zadrzanog kandidata sa najvecim conf medju prvih 3).
            KONTROLA: postavka "m0 mapa, prag 0.5, K=3, bez klasifikatora" mora dati ISTE S2 kao ev_mass_v2
            (racuna se na --check test slika sa m0 kandidatima).
            IZBOR SAMO NA VAL (unaprijed): max val Dice uz val promasaj <= 0.10; ako nijedna, min promasaj.
            Test jednom; upareno vs ev_mass_v2 (promasaj, Dice, AUC po dojci), klaster bootstrap 10000.

  python -B cbis_candcls.py extract --split train ; ... --split val ; --split test
  python -B cbis_candcls.py s2 --split val ; --split test
  python -B cbis_candcls.py train
  python -B cbis_candcls.py score
  python -B cbis_candcls.py select
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from stage2 import CROP, components, crop_box, side_for, make_input
from cbis_recall import combine, stats

R = Path(r"C:\Users\User\Desktop\AjnaTest\runs")
MAPS = [R / "stage1_maps", Path(r"D:\Ajna\AjnaTestMaster\stage1_maps_neg"), Path(r"D:\Ajna\AjnaTestMaster\stage1_maps_r34_c"),
        Path(r"D:\Ajna\AjnaTestMaster\stage1_maps_r50b")]
HIRES, NATIVE = Path("D:/Ajna/CBIS_HiRes_mass"), Path("D:/Ajna/CBIS_Native_mass")
S2 = R / "stage2_mass_v2" / "best_model.pth"
REF = R / "ev_mass_v2.json"
KMAX, THR_C, CTX, MIN_SIDE, CLS_TOPK, SZ = 15, 0.3, 2.0, 512, 3, 256
SHARD = 3000                      # 3000 x 1 MB < 4 GB (FAT32)


def load_probs(W, tag):
    return [np.load(f, mmap_mode="r") for f in sorted(Path(W).glob(f"s2prob_{tag}_*.npy"), key=lambda q: int(q.stem.rsplit("_", 1)[1]))]


def recs_of(split):
    import torch
    from patch_dataset import PatchDataset
    ck = torch.load(S2, map_location="cpu", weights_only=False)
    full = PatchDataset(str(HIRES), patch=512, mode="val", abnormality="all", verbose=False)
    meta = pd.read_csv(HIRES / "metadata.csv").set_index("file")
    out = []
    for j in ck["split"][split]:
        r = full.recs[int(j)]
        out.append({"file": r["file"], "y": int(r["label"]), "patient": r["patient"],
                    "side": "LEFT" if "_LEFT_" in meta.loc[r["file"], "series"] else "RIGHT"})
    return out


def cands_for(pm, hm, nat_shape, thr=THR_C, kmax=KMAX):
    H, W = pm.shape; sy, sx = nat_shape[0] / H, nat_shape[1] / W
    comps, lab = components(pm > thr)
    comps = sorted(comps, key=lambda c: -float(pm[lab == c[5]].sum()))[:kmax]      # isti redoslijed kao two_stage
    out = []
    for c in comps:
        y0, y1, x0, x1 = c[:4]
        side = side_for((y1 - y0) * sy, (x1 - x0) * sx, CTX, MIN_SIDE)
        box = crop_box((y0 + y1) / 2 * sy, (x0 + x1) / 2 * sx, side, *nat_shape)
        out.append({"hb": [y0, y1, x0, x1], "nb": list(map(int, box)), "mass": float(pm[lab == c[5]].sum()),
                    "pos": bool(hm[lab == c[5]].any())})
    return out


W_DEF = Path("D:/Ajna/CBIS2026_candcls")
# v2 (10.10.): train mape ostala 3 modela (stage1_dump --splits train, bez TTA kao cosema train mape)
MAPS_TRAIN = [MAPS[0]] + [W_DEF / f"maps_train_{m}" for m in ("neg", "r34_c", "r50b")]


def load_maps(f, src, split=None):
    if src == "m0":
        return np.load(MAPS[0] / f).astype(np.float32) / 255.0
    dirs = MAPS_TRAIN if split == "train" else MAPS
    return combine([np.load(m / f).astype(np.float32) / 255.0 for m in dirs], "max")


def cmd_extract(a):
    W = Path(a.work); W.mkdir(parents=True, exist_ok=True)
    src = a.train_src if a.split == "train" else a.src
    rows, crops, t0 = [], [], time.time()
    recs = recs_of(a.split)[:a.limit or None]
    for i, r in enumerate(recs):
        f = r["file"]; pm = load_maps(f, src, a.split); hm = np.load(HIRES / "masks" / f) > 0
        nat = np.load(NATIVE / "images" / f, mmap_mode="r")
        cs = cands_for(pm, hm, nat.shape, a.thr, a.kmax)
        for c in cs:
            x = make_input(nat, c["nb"], CROP, 1)
            c["ci"] = len(crops); crops.append(cv2.resize(np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8), (SZ, SZ), interpolation=cv2.INTER_AREA))
        rows.append({**r, "cands": cs, "lesion_any": bool(hm.any()), "nat_shape": list(nat.shape)})
        if i % 100 == 0:
            print(f"  {a.split} {i}/{len(recs)} ({time.time() - t0:.0f}s) kand {len(crops)}", flush=True)
    tag = f"{a.split}_{src}" + (f"_t{a.thr}_k{a.kmax}" if (a.thr, a.kmax) != (THR_C, KMAX) else "")
    np.save(W / f"crops_{tag}.npy", np.stack(crops) if crops else np.zeros((0, SZ, SZ), np.uint8))
    (W / f"cands_{tag}.json").write_text(json.dumps({"src": src, "thr": a.thr, "kmax": a.kmax, "rows": rows}))
    npos = sum(c["pos"] for r in rows for c in r["cands"])
    hit = np.mean([any(c["pos"] for c in r["cands"]) for r in rows])
    print(f"EXTRACT {tag}: slika {len(rows)}, kandidata {len(crops)} (poz {npos}), plafon faze 1 {hit:.3f}", flush=True)


def cmd_s2(a):
    import torch
    from config import get_device, select_amp_dtype
    from evaluate import load_checkpoint
    from stage2_eval import stage2_crop
    W = Path(a.work); dev = get_device(verbose=False); amp, _ = select_amp_dtype(dev, "auto", verbose=False)
    m, _, ck = load_checkpoint(str(S2), dev); m._crop = ck.get("crop", CROP); m._channels = ck.get("in_channels", 1)
    assert (ck.get("context", 2.0), ck.get("min_side", 512), m._channels) == (CTX, MIN_SIDE, 1)
    tag = a.tag or f"{a.split}_{a.src}"
    C = json.loads((W / f"cands_{tag}.json").read_text())
    n = sum(len(r["cands"]) for r in C["rows"])
    # float32 (kao platno u two_stage; float16 mijenja piksele na pragu). D: je FAT32 -> dijelovi po SHARD kandidata
    shards = [np.lib.format.open_memmap(W / f"s2prob_{tag}_{j}.npy", mode="w+", dtype=np.float32,
                                        shape=(min(SHARD, n - j * SHARD), CROP, CROP)) for j in range((n + SHARD - 1) // SHARD)]
    t0, k = time.time(), 0
    for i, r in enumerate(C["rows"]):
        nat = np.load(NATIVE / "images" / r["file"], mmap_mode="r")
        for c in r["cands"]:
            x = make_input(nat, c["nb"], m._crop, 1)
            seg, cls = stage2_crop(m, x, dev, amp)
            p = 1.0 / (1.0 + np.exp(-seg))
            if p.shape[0] != CROP:
                p = cv2.resize(p, (CROP, CROP), interpolation=cv2.INTER_AREA)
            c["s2i"], c["s2cls"], c["s2conf"] = k, float(cls), float(p.max())
            c["_p"] = None
            shards[k // SHARD][k % SHARD] = p.astype(np.float32); k += 1
        if i % 50 == 0:
            print(f"  s2 {tag} {i}/{len(C['rows'])} ({time.time() - t0:.0f}s)", flush=True)
    for sh in shards:
        sh.flush()
    for r in C["rows"]:
        for c in r["cands"]:
            c.pop("_p", None)
    (W / f"cands_{tag}.json").write_text(json.dumps(C))
    print(f"S2 {tag} GOTOV: {k} kandidata, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- klasifikator
def build_cls():
    import torch.nn as nn
    import torchvision.models as tvm
    m = tvm.resnet34(weights="IMAGENET1K_V1"); m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 1))
    return m


_M = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]; _S = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def prep(u8, rng=None):
    x = u8.astype(np.float32) / 255.0
    if rng is not None:
        if rng.random() < 0.5: x = x[:, ::-1]
        if rng.random() < 0.5: x = x[::-1]
        x = np.rot90(x, rng.integers(4))
        x = np.clip(x * rng.uniform(0.85, 1.15) + rng.uniform(-0.06, 0.06), 0, 1)
    return (np.repeat(np.ascontiguousarray(x)[None], 3, 0) - _M) / _S


def cmd_train(a):
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import roc_auc_score
    W = Path(a.work); dev = torch.device(a.device); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    Xtr = np.load(W / f"crops_{a.train_tag}.npy", mmap_mode="r"); Ctr = json.loads((W / f"cands_{a.train_tag}.json").read_text())
    Xva = np.load(W / f"crops_val_{a.src}.npy", mmap_mode="r"); Cva = json.loads((W / f"cands_val_{a.src}.json").read_text())
    ytr = np.array([c["pos"] for r in Ctr["rows"] for c in r["cands"]], np.float32)
    yva = np.array([c["pos"] for r in Cva["rows"] for c in r["cands"]], np.float32)
    print(f"[CLS] train {len(ytr)} (poz {int(ytr.sum())}), val {len(yva)} (poz {int(yva.sum())})", flush=True)
    m = build_cls().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(ytr) // a.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    posw = torch.tensor(float((ytr == 0).sum() / max(1, ytr.sum())), device=dev)
    best, bad = -1, 0
    for ep in range(1, a.epochs + 1):
        m.train(); perm = rng.permutation(len(ytr)); t1 = time.time(); tl = []
        for b in range(len(ytr) // a.bs):
            ix = np.sort(perm[b * a.bs:(b + 1) * a.bs])
            X = torch.from_numpy(np.stack([prep(Xtr[i], rng) for i in ix])).to(dev); y = torch.from_numpy(ytr[ix]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg = m(X)[:, 0]
            loss = F.binary_cross_entropy_with_logits(lg.float(), y, pos_weight=posw)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tl.append(loss.item())
        pv = predict(m, Xva, dev); auc = roc_auc_score(yva, pv) if 0 < yva.sum() < len(yva) else float("nan")
        mark = ""
        if auc > best:
            best, bad, mark = auc, 0, " *"; torch.save({"model": m.state_dict(), "epoch": ep, "val_auc": auc, "train_tag": a.train_tag}, W / a.cls_name)
        else:
            bad += 1
        print(f"ep {ep:3d} loss {np.mean(tl):.4f} | val AUC kandidata {auc:.4f} | {time.time() - t1:.0f}s{mark}", flush=True)
        if bad >= a.early_stop:
            print("EARLY STOP"); break
    print("CLS GOTOV, best val AUC", round(best, 4))


def predict(m, X, dev, bs=64):
    import torch
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(np.stack([prep(X[j]) for j in range(i, min(len(X), i + bs))])).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                a_ = m(xb)[:, 0].float(); b_ = m(torch.flip(xb, (3,)))[:, 0].float()
            out.append(((a_ + b_) / 2).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def cmd_score(a):
    import torch
    W = Path(a.work); dev = torch.device(a.device)
    m = build_cls(); ck = torch.load(W / a.cls_name, map_location="cpu", weights_only=False); m.load_state_dict(ck["model"]); m.to(dev)
    for sp in ("val", "test"):
        tag = f"{sp}_{a.src}"; C = json.loads((W / f"cands_{tag}.json").read_text())
        p = predict(m, np.load(W / f"crops_{tag}.npy", mmap_mode="r"), dev)
        for r in C["rows"]:
            for c in r["cands"]:
                c[a.score_key] = float(p[c["ci"]])
        (W / f"cands_{tag}.json").write_text(json.dumps(C)); print(f"SCORE {tag}: {len(p)} kandidata (epoha {ck['epoch']})")


# ---------------------------------------------------------------- slaganje sistema i izbor
def assemble(r, probs, hm, keep_idx):
    """Platno = max faze 2 preko zadrzanih kandidata (kao two_stage); klasifikacija iz najsigurnijeg medju prvih CLS_TOPK."""
    H, W = hm.shape
    nat_shape = tuple(r["nat_shape"]); sy, sx = nat_shape[0] / H, nat_shape[1] / W
    canvas = np.zeros((H, W), np.float32); best_conf, best_cls = -1.0, 0.0
    for j, ci in enumerate(keep_idx):
        c = r["cands"][ci]; box = c["nb"]
        prob = np.asarray(probs[c["s2i"] // SHARD][c["s2i"] % SHARD], np.float32)
        if j < CLS_TOPK and c["s2conf"] > best_conf:
            best_conf, best_cls = c["s2conf"], c["s2cls"]
        hy0, hx0 = int(round(box[0] / sy)), int(round(box[2] / sx))
        hh, ww = max(1, int(round((box[1] - box[0]) / sy))), max(1, int(round((box[3] - box[2]) / sx)))
        pr = cv2.resize(prob, (ww, hh), interpolation=cv2.INTER_LINEAR)
        cy0, cx0, cy1, cx1 = max(0, hy0), max(0, hx0), min(H, hy0 + hh), min(W, hx0 + ww)
        if cy1 > cy0 and cx1 > cx0:
            canvas[cy0:cy1, cx0:cx1] = np.maximum(canvas[cy0:cy1, cx0:cx1], pr[cy0 - hy0:cy1 - hy0, cx0 - hx0:cx1 - hx0])
    return canvas, best_cls, best_conf


def build_rows(C, probs, keep_fn, s1cls):
    out = []
    for r in C["rows"]:
        hm = np.load(HIRES / "masks" / r["file"]) > 0
        keep = keep_fn(r["cands"])
        canvas, bc, bf = assemble(r, probs, hm, keep)
        out.append({"file": r["file"], "y": r["y"], "patient": r["patient"], "side": r["side"], "s1cls": s1cls[r["file"]],
                    "S2": stats(canvas, hm), "s2cls": bc, "s2conf": bf, "n_comp": len(keep)})
    return out


def keep_rule(K, t):
    return lambda cs: [i for i, c in enumerate(cs) if t is None or c["clsp"] >= t][:K]


def cmd_select(a):
    from sklearn.metrics import roc_auc_score
    from stage2_eval import THR, glob_dice, miss
    from cbis_recall import kbest, breast_table, logit, NB
    W = Path(a.work); ref = json.loads(REF.read_text()); s1cls = json.loads((MAPS[0] / "cls.json").read_text())
    res = {"pravilo": "max val Dice (prag sa val) uz val promasaj <= 0.10; ako nijedna, min val promasaj", "kontrola": None}
    # ---- kontrola: m0 / prag 0.5 / K=3 / bez klasifikatora == ev_mass_v2 (prvih --check test slika)
    ctag = "test_m0_t0.5_k3"
    if (W / f"cands_{ctag}.json").exists():
        Cc = json.loads((W / f"cands_{ctag}.json").read_text()); Pc = load_probs(W, ctag)
        rc = build_rows(Cc, Pc, keep_rule(3, None), s1cls); rr = ref["test"][:len(rc)]
        assert [x["file"] for x in rc] == [x["file"] for x in rr]
        same = sum([list(map(list, x["S2"]))] == [list(map(list, y["S2"]))] for x, y in zip(rc, rr))
        dmax = max(int(np.abs(np.array(x["S2"]) - np.array(y["S2"])).max()) for x, y in zip(rc, rr))
        res["kontrola"] = {"slika": len(rc), "S2_identicno": int(same), "max_razlika_piksela": dmax,
                           "max_razlika_s2cls": float(max(abs(x["s2cls"] - y["s2cls"]) for x, y in zip(rc, rr)))}
        print("[KONTROLA]", res["kontrola"], flush=True)
    C = {sp: json.loads((W / f"cands_{sp}_{a.src}.json").read_text()) for sp in ("val", "test")}
    P = {sp: load_probs(W, f"{sp}_{a.src}") for sp in ("val", "test")}
    for sp in ("val", "test"):
        assert [r["file"] for r in C[sp]["rows"]] == [r["file"] for r in ref[sp]], f"{sp}: druge slike"
    grid = [(K, t) for K in (3, 5, 8, 10, 15) for t in (None, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0)]
    tab = {}
    for K, t in grid:
        v = build_rows(C["val"], P["val"], keep_rule(K, t), s1cls); k = kbest(v)
        tab[f"K{K}|t{t}"] = {"K": K, "t": t, "k": k, "seg_thr": float(THR[k]), "dice_val": glob_dice(v, "S2", k), "miss_val": miss(v, "S2", k),
                             "kand_po_slici_val": float(np.mean([x["n_comp"] for x in v]))}
        print(f"  K{K} t{t}: val Dice {tab[f'K{K}|t{t}']['dice_val']:.4f} promasaj {tab[f'K{K}|t{t}']['miss_val']:.3f} "
              f"kand {tab[f'K{K}|t{t}']['kand_po_slici_val']:.1f}", flush=True)
    ok = [x for x in tab if tab[x]["miss_val"] <= 0.10]
    # dopuna 07.10. (sesija za rad, upisano prije testa t-2): izjednacenje u rezervnom pravilu -> veci val Dice
    pick = max(ok, key=lambda x: tab[x]["dice_val"]) if ok else min(tab, key=lambda x: (tab[x]["miss_val"], -tab[x]["dice_val"]))
    if a.force_cfg:
        res["izbor_napomena"] = f"rucno {a.force_cfg} (dopuna pravila za izjednacenje; prvi test t-3 u candcls_select.json)"
        pick = a.force_cfg
    K, t = tab[pick]["K"], tab[pick]["t"]
    nv = build_rows(C["val"], P["val"], keep_rule(K, t), s1cls); nt = build_rows(C["test"], P["test"], keep_rule(K, t), s1cls)
    kn, kr = kbest(nv), kbest(ref["val"]); rt = ref["test"]
    sfx = a.suffix
    (W / f"ev_mass_candcls{sfx}.json").write_text(json.dumps({"thr": THR.tolist(), "cfg": pick, "val": nv, "test": nt}))
    bn, br = breast_table(nt), breast_table(rt); assert list(bn.index) == list(br.index)
    pat = np.array([x["patient"] for x in rt]); up = np.unique(pat)
    rows_of = {q: np.nonzero(pat == q)[0] for q in up}; br_of = {q: np.nonzero(br.pat.values == q)[0] for q in up}
    mr = lambda R, kk, ix: float(np.mean([2 * R[i]["S2"][kk][0] / (2 * R[i]["S2"][kk][0] + R[i]["S2"][kk][1] + R[i]["S2"][kk][2] + 1e-6) < 0.01 for i in ix]))

    def st(ix, bx):
        o = {"dice_novo": glob_dice(nt, "S2", kn, ix), "dice_ref": glob_dice(rt, "S2", kr, ix),
             "nadjeno_novo": 1 - mr(nt, kn, ix), "nadjeno_ref": 1 - mr(rt, kr, ix)}
        o["diff_dice"] = o["dice_novo"] - o["dice_ref"]; o["diff_nadjeno"] = o["nadjeno_novo"] - o["nadjeno_ref"]
        yb = bn.y.values[bx]
        if len(set(yb)) == 2:
            o["auc_dojka_novo"] = roc_auc_score(yb, bn.p.values[bx]); o["auc_dojka_ref"] = roc_auc_score(yb, br.p.values[bx])
            o["diff_auc_dojka"] = o["auc_dojka_novo"] - o["auc_dojka_ref"]
        return o
    point = st(np.arange(len(rt)), np.arange(len(br)))
    rng = np.random.default_rng(0); acc = {}
    for _ in range(NB):
        pk = up[rng.integers(0, len(up), len(up))]
        for kk, v in st(np.concatenate([rows_of[q] for q in pk]), np.concatenate([br_of[q] for q in pk])).items():
            acc.setdefault(kk, []).append(v)
    ci = {kk: {"ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], "p_gt0": float(np.mean(np.array(v) > 0))} for kk, v in acc.items()}
    res.update({"postavke_val": tab, "izbor(val)": pick, "seg_thr(val)": {"novo": float(THR[kn]), "ref": float(THR[kr])},
                "test_slika": len(rt), "test_pacijenata": len(up), "bootstrap": f"{NB}, klaster = pacijent", "point": point, "ci": ci,
                "kand_po_slici_test": float(np.mean([x["n_comp"] for x in nt]))})
    res["usvajanje(predreg.)"] = {"nadjeno_tacka>=ref": bool(point["diff_nadjeno"] >= 0),
                                  "dice_donja>-0.03": bool(ci["diff_dice"]["ci95"][0] > -0.03),
                                  "auc_dojka_donja>-0.03": bool(ci["diff_auc_dojka"]["ci95"][0] > -0.03)}
    res["usvojeno"] = all(res["usvajanje(predreg.)"].values()); res["cilj_0.90_nadjeno"] = bool(point["nadjeno_novo"] >= 0.90)
    (W / f"candcls_select{sfx}.json").write_text(json.dumps(res, indent=1))
    print("IZBOR", pick, json.dumps({k: round(v, 4) for k, v in point.items()}))
    print("SELECT GOTOV")


# ---------------------------------------------------------------- v2 (10.10.): porodice A (zamjena) i B (ref + dodatni)
def assemble_items(nat_shape, items, hm):
    """items: lista (kandidat, prob dijelovi) redom; platno = max, klasifikacija iz prvih CLS_TOPK (kao two_stage)."""
    H, W = hm.shape; sy, sx = nat_shape[0] / H, nat_shape[1] / W
    canvas = np.zeros((H, W), np.float32); best_conf, best_cls = -1.0, 0.0
    for j, (c, P) in enumerate(items):
        box = c["nb"]; prob = np.asarray(P[c["s2i"] // SHARD][c["s2i"] % SHARD], np.float32)
        if j < CLS_TOPK and c["s2conf"] > best_conf:
            best_conf, best_cls = c["s2conf"], c["s2cls"]
        hy0, hx0 = int(round(box[0] / sy)), int(round(box[2] / sx))
        hh, ww = max(1, int(round((box[1] - box[0]) / sy))), max(1, int(round((box[3] - box[2]) / sx)))
        pr = cv2.resize(prob, (ww, hh), interpolation=cv2.INTER_LINEAR)
        cy0, cx0, cy1, cx1 = max(0, hy0), max(0, hx0), min(H, hy0 + hh), min(W, hx0 + ww)
        if cy1 > cy0 and cx1 > cx0:
            canvas[cy0:cy1, cx0:cx1] = np.maximum(canvas[cy0:cy1, cx0:cx1], pr[cy0 - hy0:cy1 - hy0, cx0 - hx0:cx1 - hx0])
    return canvas, best_cls, best_conf


def inside_ref(c, refs):
    y0, y1, x0, x1 = c["hb"]; cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    return any(r["hb"][0] <= cy <= r["hb"][1] and r["hb"][2] <= cx <= r["hb"][3] for r in refs)


def rows_v2(Cmax, Pmax, Cref, Pref, cfg, s1cls, key):
    out = []
    for rm, rr in zip(Cmax["rows"], Cref["rows"]):
        assert rm["file"] == rr["file"]
        hm = np.load(HIRES / "masks" / rm["file"]) > 0
        if cfg["fam"] == "A":
            items = [(c, Pmax) for c in rm["cands"] if cfg["t"] is None or c[key] >= cfg["t"]][:cfg["K"]]
        else:
            items = [(c, Pref) for c in rr["cands"]]
            extra = [c for c in rm["cands"] if cfg["t"] is not None and c[key] >= cfg["t"] and not inside_ref(c, rr["cands"])]
            items += [(c, Pmax) for c in extra[:cfg["E"]]]
        canvas, bc, bf = assemble_items(tuple(rm["nat_shape"]), items, hm)
        out.append({"file": rm["file"], "y": rm["y"], "patient": rm["patient"], "side": rm["side"], "s1cls": s1cls[rm["file"]],
                    "S2": stats(canvas, hm), "s2cls": bc, "s2conf": bf, "n_comp": len(items)})
    return out


def cmd_select_v2(a):
    from sklearn.metrics import roc_auc_score
    from stage2_eval import THR, glob_dice, miss
    from cbis_recall import kbest, breast_table, NB
    W = Path(a.work); ref = json.loads(REF.read_text()); s1cls = json.loads((MAPS[0] / "cls.json").read_text()); key = a.score_key
    C = {sp: json.loads((W / f"cands_{sp}_max.json").read_text()) for sp in ("val", "test")}
    P = {sp: load_probs(W, f"{sp}_max") for sp in ("val", "test")}
    CR = {sp: json.loads((W / f"cands_{sp}_m0_t0.5_k3.json").read_text()) for sp in ("val", "test")}
    PR = {sp: load_probs(W, f"{sp}_m0_t0.5_k3") for sp in ("val", "test")}
    for sp in ("val", "test"):
        assert [r["file"] for r in C[sp]["rows"]] == [r["file"] for r in ref[sp]] == [r["file"] for r in CR[sp]["rows"]]
    res = {"pravilo": "medju A i B sa val Dice >= val Dice ref - 0.01: max val nadjeno; izjednacenje -> veci val Dice; nijedna -> nema testa",
           "kljuc_klasifikatora": key}
    kon = {}
    for sp in ("val", "test"):                      # KONTROLA: B bez dodatnih == ev_mass_v2 na svim slikama
        rows = rows_v2(C[sp], P[sp], CR[sp], PR[sp], {"fam": "B", "t": None, "E": 0}, s1cls, key)
        kon[sp] = {"slika": len(rows),
                   "S2_identicno": int(sum([list(map(list, x["S2"]))] == [list(map(list, y["S2"]))] for x, y in zip(rows, ref[sp]))),
                   "max_razlika_s2cls": float(max(abs(x["s2cls"] - y["s2cls"]) for x, y in zip(rows, ref[sp])))}
    res["kontrola_B_bez_dodatnih"] = kon; print("[KONTROLA]", kon, flush=True)
    kr = kbest(ref["val"]); ref_val_dice = glob_dice(ref["val"], "S2", kr); ref_val_found = 1 - miss(ref["val"], "S2", kr)
    grid = [{"fam": "A", "K": K, "t": t} for K in (3, 5, 8, 10, 15) for t in (None, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0)]
    grid += [{"fam": "B", "t": t, "E": E} for t in (-1.0, 0.0, 1.0, 2.0, 3.0) for E in (2, 5)]
    tab = {}
    for cfg in grid:
        name = f"A|K{cfg['K']}|t{cfg['t']}" if cfg["fam"] == "A" else f"B|t{cfg['t']}|E{cfg['E']}"
        v = rows_v2(C["val"], P["val"], CR["val"], PR["val"], cfg, s1cls, key); k = kbest(v)
        tab[name] = {**cfg, "seg_thr": float(THR[k]), "dice_val": glob_dice(v, "S2", k), "nadjeno_val": 1 - miss(v, "S2", k),
                     "kand_po_slici_val": float(np.mean([x["n_comp"] for x in v]))}
        print(f"  {name}: val Dice {tab[name]['dice_val']:.4f} nadjeno {tab[name]['nadjeno_val']:.3f} "
              f"kand {tab[name]['kand_po_slici_val']:.1f}", flush=True)
    # sekundarno (sesija za rad 10.10., bez odluke): v1 izbor K15|t-2 sa STARIM klasifikatorom (kljuc "clsp") na val,
    # da se vidi koliko pomazu same nove train mape (ista postavka sa novim je A|K15|t-2.0 u tabeli)
    v1 = rows_v2(C["val"], P["val"], CR["val"], PR["val"], {"fam": "A", "K": 15, "t": -2.0}, s1cls, "clsp"); k1 = kbest(v1)
    res["sekundarno_v1_klasifikator_A|K15|t-2.0"] = {"dice_val": glob_dice(v1, "S2", k1), "nadjeno_val": 1 - miss(v1, "S2", k1),
                                                     "seg_thr": float(THR[k1]), "kand_po_slici_val": float(np.mean([x["n_comp"] for x in v1]))}
    ok = [n for n in tab if tab[n]["dice_val"] >= ref_val_dice - 0.01]
    res.update({"ref_val": {"dice": ref_val_dice, "nadjeno": ref_val_found}, "postavke_val": tab})
    if not ok:
        res["izbor(val)"] = None; (W / "candcls_v2_select.json").write_text(json.dumps(res, indent=1))
        print("NIJEDNA POSTAVKA NE ZADOVOLJAVA PRAVILO"); return
    pick = max(ok, key=lambda n: (tab[n]["nadjeno_val"], tab[n]["dice_val"]))
    cfg = {k: tab[pick][k] for k in ("fam", "K", "t", "E") if k in tab[pick]}
    nv = rows_v2(C["val"], P["val"], CR["val"], PR["val"], cfg, s1cls, key)
    nt = rows_v2(C["test"], P["test"], CR["test"], PR["test"], cfg, s1cls, key)
    kn = kbest(nv); rt = ref["test"]
    (W / "ev_mass_candcls_v2.json").write_text(json.dumps({"thr": THR.tolist(), "cfg": pick, "val": nv, "test": nt}))
    bn, br = breast_table(nt), breast_table(rt); assert list(bn.index) == list(br.index)
    pat = np.array([x["patient"] for x in rt]); up = np.unique(pat)
    rows_of = {q: np.nonzero(pat == q)[0] for q in up}; br_of = {q: np.nonzero(br.pat.values == q)[0] for q in up}

    def mr(R, kk, ix):
        return float(np.mean([2 * R[i]["S2"][kk][0] / (2 * R[i]["S2"][kk][0] + R[i]["S2"][kk][1] + R[i]["S2"][kk][2] + 1e-6) < 0.01 for i in ix]))

    def st(ix, bx):
        o = {"dice_novo": glob_dice(nt, "S2", kn, ix), "dice_ref": glob_dice(rt, "S2", kr, ix),
             "nadjeno_novo": 1 - mr(nt, kn, ix), "nadjeno_ref": 1 - mr(rt, kr, ix)}
        o["diff_dice"] = o["dice_novo"] - o["dice_ref"]; o["diff_nadjeno"] = o["nadjeno_novo"] - o["nadjeno_ref"]
        yb = bn.y.values[bx]
        if len(set(yb)) == 2:
            o["auc_dojka_novo"] = roc_auc_score(yb, bn.p.values[bx]); o["auc_dojka_ref"] = roc_auc_score(yb, br.p.values[bx])
            o["diff_auc_dojka"] = o["auc_dojka_novo"] - o["auc_dojka_ref"]
        return o
    point = st(np.arange(len(rt)), np.arange(len(br))); rng = np.random.default_rng(0); acc = {}
    for _ in range(NB):
        pk = up[rng.integers(0, len(up), len(up))]
        for kk, v in st(np.concatenate([rows_of[q] for q in pk]), np.concatenate([br_of[q] for q in pk])).items():
            acc.setdefault(kk, []).append(v)
    ci = {kk: {"ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], "p_gt0": float(np.mean(np.array(v) > 0))}
          for kk, v in acc.items()}
    res.update({"izbor(val)": pick, "seg_thr(val)": {"novo": float(THR[kn]), "ref": float(THR[kr])}, "test_slika": len(rt),
                "test_pacijenata": len(up), "bootstrap": f"{NB}, klaster = pacijent", "point": point, "ci": ci,
                "kand_po_slici_test": float(np.mean([x["n_comp"] for x in nt]))})
    res["usvajanje(predreg.)"] = {"nadjeno_tacka>=ref": bool(point["diff_nadjeno"] >= 0),
                                  "dice_donja>-0.03": bool(ci["diff_dice"]["ci95"][0] > -0.03),
                                  "auc_dojka_donja>-0.03": bool(ci["diff_auc_dojka"]["ci95"][0] > -0.03)}
    res["usvojeno"] = all(res["usvajanje(predreg.)"].values()); res["cilj_0.90_nadjeno"] = bool(point["nadjeno_novo"] >= 0.90)
    (W / "candcls_v2_select.json").write_text(json.dumps(res, indent=1))
    print("IZBOR", pick, json.dumps({k: round(v, 4) for k, v in point.items()})); print("SELECT V2 GOTOV")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "s2", "train", "score", "select", "select_v2"])
    ap.add_argument("--work", default="D:/Ajna/CBIS2026_candcls")
    ap.add_argument("--split", default="val")
    ap.add_argument("--src", default="max")
    ap.add_argument("--thr", type=float, default=THR_C)
    ap.add_argument("--kmax", type=int, default=KMAX)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force-cfg", default="")
    ap.add_argument("--train-src", default="m0", help="v2: max (train mape sva 4 modela)")
    ap.add_argument("--train-tag", default="train_m0")
    ap.add_argument("--cls-name", default="cls_best.pth")
    ap.add_argument("--score-key", default="clsp")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--early-stop", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"extract": cmd_extract, "s2": cmd_s2, "train": cmd_train, "score": cmd_score, "select": cmd_select, "select_v2": cmd_select_v2}[a.cmd](a)
