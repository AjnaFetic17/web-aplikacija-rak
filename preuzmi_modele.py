#!/usr/bin/env python3
"""
preuzmi_modele.py — povuce modele iz priloga uz izdanja privatnog repoa.
(Demo snimci nisu ovdje: oni su u repou, u demo/.)

    python3 preuzmi_modele.py             # sve: osnovni modeli + blago osjetljivi rezim
    python3 preuzmi_modele.py --sta modeli      # samo ono bez cega aplikacija ne radi (~1,4 GB)
    python3 preuzmi_modele.py --sta osjetljivi  # samo cetiri modela za rezim "blago osjetljivi"
    python3 preuzmi_modele.py --provjeri  # samo provjeri sta nedostaje, nista ne preuzima

Trazi GitHub CLI (`gh`) i prijavu (`gh auth login`) jer je repo privatan.
Spisak fajlova, njihova odredista i sha256 su u modeli.json; vec preuzeti fajlovi se preskacu.
"""
import argparse, hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAN = json.loads((HERE / "modeli.json").read_text(encoding="utf-8"))


def sha256(p, blok=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(blok), b""):
            h.update(b)
    return h.hexdigest()


def u_redu(stavka):
    p = HERE / stavka["putanja"]
    return p.exists() and p.stat().st_size == stavka["bajtova"]


def repo_slug():
    url = subprocess.run(["git", "remote", "get-url", "origin"], cwd=HERE,
                         capture_output=True, text=True).stdout.strip()
    if not url:
        sys.exit("nema git remote 'origin' — pokreni skriptu u kloniranom repou")
    url = url.removesuffix(".git")
    if url.startswith("git@"):
        url = url.split(":", 1)[1]
    else:
        url = "/".join(url.split("/")[-2:])
    return url


def gh_ok():
    if shutil.which("gh") is None:
        sys.exit("nema GitHub CLI. Instaliraj ga: brew install gh, pa `gh auth login`")
    if subprocess.run(["gh", "auth", "status"], capture_output=True).returncode != 0:
        sys.exit("gh nije prijavljen — pokreni `gh auth login`")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--sta", choices=["modeli", "osjetljivi", "sve"], default="sve")
    a.add_argument("--tag", default=None, help="preuzmi sve iz ovog izdanja umjesto iz onog u modeli.json")
    a.add_argument("--provjeri", action="store_true")
    a = a.parse_args()

    stavke = (MAN["fajlovi"] if a.sta in ("modeli", "sve") else []) + \
             (MAN.get("osjetljivi", []) if a.sta in ("osjetljivi", "sve") else [])
    treba = [s for s in stavke if not u_redu(s)]
    mb = sum(s["bajtova"] for s in treba) / 1e6
    print(f"{len(stavke)} fajlova u spisku, nedostaje {len(treba)} ({mb:.0f} MB)")
    if a.provjeri or not treba:
        for s in treba:
            print(f"  nedostaje  {s['putanja']}")
        return 0 if not treba else 1

    gh_ok()
    slug = repo_slug()
    with tempfile.TemporaryDirectory() as td:
        for i, s in enumerate(treba, 1):
            print(f"[{i}/{len(treba)}] {s['prilog']}  ({s['bajtova']/1e6:.0f} MB)")
            tag = a.tag or s.get("izdanje", MAN["izdanje"])
            subprocess.run(["gh", "release", "download", tag, "--repo", slug,
                            "--pattern", s["prilog"], "--dir", td, "--clobber"], check=True)
            tmp = Path(td) / s["prilog"]
            if tmp.stat().st_size != s["bajtova"]:
                sys.exit(f"{s['prilog']}: pogresna velicina")
            print("        provjera sha256...", end="", flush=True)
            if sha256(tmp) != s["sha256"]:
                sys.exit(f"\n{s['prilog']}: sha256 se ne poklapa")
            print(" u redu")
            cilj = HERE / s["putanja"]
            cilj.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tmp), cilj)
    print("gotovo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
