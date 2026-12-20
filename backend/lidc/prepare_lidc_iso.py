"""
LIDC_Full2026 -> izotropni 1 mm volumeni za 3D UNet.

CT skenovi imaju razlicit razmak (piksel 0.46-0.98 mm, presjeci 0.6-5 mm), a 3D
konvolucija pretpostavlja da je voksel svuda isti. Zato se sve preuzorkuje na
1 x 1 x 1 mm i odsijece na okvir tijela (sve van tijela je zrak i samo trosi VRAM).

Izlaz (novi folder): D:\\Ajna\\LIDC_Iso1mm
  vol/<scan>.npy   int16 HU (Z, Y, X) na 1 mm
  mask/<scan>.npy  uint8 labela nodule (najblizi susjed)
  nodules.csv      centri nodula preracunati u nove koordinate (mm == voksel)
  scans.csv        oblik, pomak odsijecanja, originalni razmak

  python -B prepare_lidc_iso.py --workers 3
"""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
SRC = Path(r"D:\Ajna\LIDC_Full2026")
OUT = Path(r"D:\Ajna\LIDC_Iso1mm")
MM = 1.0


def body_box(vol, margin=4):
    """Okvir najvece komponente > -500 HU (tijelo, bez stola ako je odvojen)."""
    from scipy import ndimage
    b = vol[:, ::4, ::4] > -500
    lab, n = ndimage.label(b)
    if n == 0:
        return (slice(0, vol.shape[0]), slice(0, vol.shape[1]), slice(0, vol.shape[2]))
    sizes = ndimage.sum(b, lab, range(1, n + 1))
    bb = ndimage.find_objects((lab == 1 + int(np.argmax(sizes))).astype(np.uint8))[0]
    z, y, x = bb
    return (slice(max(0, z.start - margin), min(vol.shape[0], z.stop + margin)),
            slice(max(0, y.start * 4 - margin), min(vol.shape[1], y.stop * 4 + margin)),
            slice(max(0, x.start * 4 - margin), min(vol.shape[2], x.stop * 4 + margin)))


def process(row):
    from scipy import ndimage
    s = row["scan"]
    t0 = time.time()
    vol = np.load(SRC / "vol" / f"{s}.npy")
    msk = np.load(SRC / "mask" / f"{s}.npy")
    box = body_box(vol)
    vol, msk = vol[box], msk[box]
    f = (row["slice_spacing"] / MM, row["pixel_spacing"] / MM, row["pixel_spacing"] / MM)
    v = ndimage.zoom(vol.astype(np.float32), f, order=1).round().astype(np.int16)
    m = ndimage.zoom(msk, f, order=0)
    # sitne nodule ne smiju nestati pri preuzorkovanju
    lost = [int(k) for k in np.unique(msk[msk > 0]) if not (m == k).any()]
    for k in lost:
        zz, yy, xx = np.nonzero(msk == k)
        m[min(int(zz.mean() * f[0]), m.shape[0] - 1), min(int(yy.mean() * f[1]), m.shape[1] - 1),
          min(int(xx.mean() * f[2]), m.shape[2] - 1)] = k
    np.save(OUT / "vol" / f"{s}.npy", v); np.save(OUT / "mask" / f"{s}.npy", m)
    info = {"scan": s, "patient_id": row["patient_id"], "z": v.shape[0], "y": v.shape[1], "x": v.shape[2],
            "off_z": box[0].start, "off_y": box[1].start, "off_x": box[2].start,
            "fz": f[0], "fy": f[1], "fx": f[2], "slice_thickness": row["slice_thickness"],
            "lost_restored": len(lost), "sec": round(time.time() - t0, 1)}
    (OUT / "meta" / f"{s}.json").write_text(json.dumps(info))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    for d in ("vol", "mask", "meta"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    scans = pd.read_csv(SRC / "scans.csv")
    todo = [r for r in scans.to_dict("records") if not (OUT / "meta" / f"{r['scan']}.json").exists()]
    print(f"[ISO] skenova {len(scans)}, ostalo {len(todo)}"); sys.stdout.flush()
    from concurrent.futures import ProcessPoolExecutor, as_completed
    t0, ok = time.time(), 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(process, r) for r in todo]
        for fu in as_completed(futs):
            try:
                fu.result(); ok += 1
            except Exception as e:
                print("  GRESKA", repr(e)); sys.stdout.flush()
            if ok % 50 == 0:
                el = time.time() - t0
                print(f"  {ok}/{len(todo)} {el / 60:.0f} min, ostalo ~{el / max(1, ok) * (len(todo) - ok) / 60:.0f} min")
                sys.stdout.flush()
    info = pd.DataFrame([json.loads(p.read_text()) for p in sorted((OUT / "meta").glob("*.json"))])
    info.to_csv(OUT / "scans.csv", index=False)
    nods = pd.read_csv(SRC / "nodules.csv").merge(info[["scan", "off_z", "off_y", "off_x", "fz", "fy", "fx"]], on="scan")
    for c, o, f in (("cz", "off_z", "fz"), ("cy", "off_y", "fy"), ("cx", "off_x", "fx")):
        nods[c] = np.where(nods[c] >= 0, (nods[c] - nods[o]) * nods[f], -1)
    for c0, c1, o, f in (("z0", "z1", "off_z", "fz"), ("y0", "y1", "off_y", "fy"), ("x0", "x1", "off_x", "fx")):
        nods[c0] = np.floor((nods[c0] - nods[o]) * nods[f]).astype(int)
        nods[c1] = np.ceil((nods[c1] - nods[o]) * nods[f]).astype(int)
    nods.drop(columns=["off_z", "off_y", "off_x", "fz", "fy", "fx"]).to_csv(OUT / "nodules.csv", index=False)
    print(f"[ISO] gotovo: {len(info)} skenova, vraceno sitnih nodula {int(info.lost_restored.sum())}, "
          f"prosjecan oblik {info[['z', 'y', 'x']].mean().round().astype(int).tolist()}")
    print("ISO GOTOV")


if __name__ == "__main__":
    main()
