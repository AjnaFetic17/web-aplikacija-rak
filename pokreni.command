#!/bin/bash
# pokreni.command — dvoklik na Macu: napravi okruzenje ako ga nema, provjeri modele i digne server.
#
# Okruzenje se pravi preko `uv` kad postoji (preporuka: brew install uv). uv donosi svoj Python 3.12
# sa ugradjenim XML modulom, pa ne zavisi od brew Pythona. Na nekim Macovima brew Python ima pokvaren
# pyexpat: tada `import plistlib` pada, platform.mac_ver() vraca prazno i pip puca jos pri pravljenju venv-a.
set -e
cd "$(dirname "$0")"

UVOZ="import flask, numpy, cv2, torch, torchvision, pydicom, scipy, pandas, matplotlib, sklearn, tqdm"
verzija() { "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null; }
zdrav() { "$1" -c 'import plistlib, platform; assert platform.mac_ver()[0]' 2>/dev/null; }

# postojeci .venv koji nije 3.11/3.12 ili ima pokvaren XML se pravi ponovo
if [ -x .venv/bin/python ]; then
  case "$(verzija ./.venv/bin/python)" in 3.11|3.12) ;; *) rm -rf .venv;; esac
  [ -x .venv/bin/python ] && ! zdrav ./.venv/bin/python && rm -rf .venv
fi

if command -v uv >/dev/null 2>&1; then
  # ---------------------------------------------------------------- put preko uv (preporuka)
  if [ ! -x .venv/bin/python ]; then
    echo "== pravim .venv preko uv (njegov Python 3.12)"
    uv venv --python 3.12 --python-preference only-managed .venv
  fi
  if ! ./.venv/bin/python -c "$UVOZ" 2>/dev/null; then
    echo "== instaliram pakete preko uv (prvi put, par minuta)"
    uv pip install --python .venv/bin/python -r requirements.txt
  fi
else
  # ---------------------------------------------------------------- put preko sistemskog Pythona
  # Verzije iz requirements.txt imaju gotove pakete samo za 3.11 i 3.12 (na 3.13 pip gradi iz izvora i pada).
  nadji_py() {
    for c in ${PY:-} python3.12 python3.11 python3; do
      command -v "$c" >/dev/null 2>&1 || continue
      case "$(verzija "$c")" in 3.11|3.12) echo "$c"; return 0;; esac
    done
    return 1
  }
  if [ ! -x .venv/bin/python ]; then
    PY=$(nadji_py) || {
      echo "!! Treba Python 3.11 ili 3.12 (nadjeno: $(verzija python3 || echo nista))."
      echo "   Najlakse:   brew install uv    pa pokreni ponovo (uv donosi svoj Python)."
      exit 1; }
    if ! zdrav "$PY"; then
      echo "!! $PY ima pokvaren XML modul (pyexpat), pa ne zna verziju macOS-a i pip ne radi:"
      "$PY" -c "import plistlib" 2>&1 | tail -3 | sed 's/^/     /'
      echo "   Rjesenje:   brew install uv    pa pokreni ponovo — uv donosi svoj ispravan Python 3.12."
      exit 1
    fi
    echo "== pravim .venv na $PY ($(verzija "$PY"))"
    "$PY" -m venv .venv
  fi
  if ! ./.venv/bin/python -c "$UVOZ" 2>/dev/null; then
    echo "== instaliram pakete (prvi put, par minuta)"
    ./.venv/bin/python -m pip install --upgrade pip
    ./.venv/bin/python -m pip install -r requirements.txt
  fi
fi

./.venv/bin/python -c "$UVOZ" || { echo "!! paketi se ne mogu uvesti — pogledaj greske iznad"; exit 1; }

echo "== provjera modela"
if ! ./.venv/bin/python preuzmi_modele.py --sta modeli --provjeri >/dev/null; then
  echo "   neki modeli nedostaju — preuzimam ih"
  ./.venv/bin/python preuzmi_modele.py --sta modeli
fi
if ! ./.venv/bin/python preuzmi_modele.py --sta kombinirani --provjeri >/dev/null; then
  echo "   kombinovani model (MIX v4, ~0,2 GB) nedostaje — preuzimam ga"
  ./.venv/bin/python preuzmi_modele.py --sta kombinirani || echo "   !! kombinovani model nije preuzet; aplikacija radi bez njega"
fi
if ! ./.venv/bin/python preuzmi_modele.py --sta osjetljivi --provjeri >/dev/null; then
  echo "   modeli za blago osjetljivi rezim mase (~1,6 GB) nedostaju — preuzimam ih"
  ./.venv/bin/python preuzmi_modele.py --sta osjetljivi || echo "   !! blago osjetljivi modeli nisu preuzeti; aplikacija radi bez tog rezima"
fi

export TORCH_HOME="$PWD/.torch"      # ImageNet tezine iz repoa, bez skidanja sa interneta
export PYTHONDONTWRITEBYTECODE=1
# Port 5000 na Macu drzi AirPlay Receiver (vraca 403 "Access denied"), zato 5050.
PORT=${PORT:-5050}
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "!! port $PORT je zauzet:"; lsof -nP -iTCP:"$PORT" -sTCP:LISTEN | sed 's/^/     /'
  echo "   Pokreni na drugom portu:   PORT=5051 ./pokreni.command"; exit 1
fi
echo "== server: http://127.0.0.1:$PORT  (Ctrl+C za kraj)"
# browser se otvara tek kad server stvarno odgovara
( for i in $(seq 60); do curl -fs "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1 && break; sleep 1; done
  open "http://127.0.0.1:$PORT" >/dev/null 2>&1 || true ) &
export PYTORCH_ENABLE_MPS_FALLBACK=1   # op koji Apple GPU nema ide na CPU umjesto greske
# UREDJAJ=auto (podrazumijevano): Apple GPU ako prodje probu, inace CPU.  UREDJAJ=cpu ./pokreni.command = uvijek CPU
exec ./.venv/bin/python -B backend/api_server.py --port "$PORT" --device "${UREDJAJ:-auto}"
