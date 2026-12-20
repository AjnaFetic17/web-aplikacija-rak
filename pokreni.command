#!/bin/bash
# pokreni.command — dvoklik na Macu: napravi okruzenje ako ga nema, provjeri modele i digne server.
set -e
cd "$(dirname "$0")"

# Verzije paketa u requirements.txt su one na kojima su mjereni rezultati i imaju gotove pakete
# (wheel) samo za Python 3.11 i 3.12. Na 3.13 pip pokusava da gradi scipy/numpy iz izvora i pada.
verzija() { "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null; }
nadji_py() {
  for c in ${PY:-} python3.12 python3.11 python3; do
    command -v "$c" >/dev/null 2>&1 || continue
    case "$(verzija "$c")" in 3.11|3.12) echo "$c"; return 0;; esac
  done
  return 1
}

if [ -x .venv/bin/python ]; then
  case "$(verzija ./.venv/bin/python)" in
    3.11|3.12) ;;
    *) echo "== .venv je na Pythonu $(verzija ./.venv/bin/python), pravim ga ponovo"; rm -rf .venv;;
  esac
fi

if [ ! -x .venv/bin/python ]; then
  PY=$(nadji_py) || {
    echo "!! Treba Python 3.11 ili 3.12 (nadjeno: $(verzija python3 || echo nista))."
    echo "   Instaliraj ga pa pokreni ponovo:   brew install python@3.12"
    exit 1; }
  echo "== pravim .venv na $PY ($(verzija "$PY"))"
  if ! "$PY" -m venv .venv; then
    # venv krije pravu gresku iz ensurepip-a; ovdje je pokazujemo.
    echo "!! pravljenje .venv-a nije uspjelo. Prava greska iz ensurepip-a:"
    "$PY" -m ensurepip --version || true
    rm -rf .venv
    echo "   Najcesce je u pitanju nepotpuna brew instalacija Pythona. Pokusaj:"
    echo "       brew reinstall python@3.12"
    exit 1
  fi
fi

# Paketi se provjeravaju svaki put: .venv zna postojati a biti prazan (prekinuta ili pala instalacija).
if ! ./.venv/bin/python -c "import flask, numpy, cv2, torch, torchvision, pydicom, scipy, pandas" 2>/dev/null; then
  echo "== instaliram pakete (prvi put, traje par minuta)"
  ./.venv/bin/pip install --upgrade pip
  ./.venv/bin/pip install -r requirements.txt
  ./.venv/bin/python -c "import flask, numpy, cv2, torch, torchvision, pydicom, scipy, pandas" || {
    echo "!! paketi se i dalje ne mogu uvesti — pogledaj greske iznad"; exit 1; }
fi

echo "== provjera modela"
if ! ./.venv/bin/python preuzmi_modele.py --sta modeli --provjeri >/dev/null; then
  echo "   neki modeli nedostaju — preuzimam ih (trebace GitHub CLI i prijava)"
  ./.venv/bin/python preuzmi_modele.py --sta modeli
fi

export TORCH_HOME="$PWD/.torch"      # ImageNet tezine iz repoa, bez skidanja sa interneta
export PYTHONDONTWRITEBYTECODE=1
echo "== server: http://127.0.0.1:5000  (Ctrl+C za kraj)"
( sleep 3; open http://127.0.0.1:5000 >/dev/null 2>&1 || true ) &
exec ./.venv/bin/python -B backend/api_server.py --port 5000
