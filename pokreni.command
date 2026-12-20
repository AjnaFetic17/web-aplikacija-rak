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
    # venv krije gresku iz ensurepip-a, a ensurepip pada UNUTAR venv-a (ne na sistemskom pythonu).
    # Zato venv pravimo bez pip-a i pustamo ensurepip da sam ispise sta mu smeta.
    echo "== venv sa pip-om nije uspio, gledam zasto"
    rm -rf .venv
    "$PY" -m venv --without-pip .venv
    if ./.venv/bin/python -m ensurepip --upgrade --default-pip 2>&1 | tail -25; [ -x .venv/bin/pip ]; then
      echo "== pip dodat naknadno, nastavljam"
    elif "$PY" -m pip install --python ./.venv/bin/python --upgrade pip 2>&1 | tail -10; [ -x .venv/bin/pip ]; then
      echo "== pip ubacen sistemskim pip-om (zaobidjen ensurepip), nastavljam"
    else
      echo
      echo "!! pip se ne moze postaviti u .venv. Ispis iznad je prava greska."
      echo "   Provjeri jos i ovo (pip podesen na --user se u venv-u ne moze):"
      for k in PIP_USER PIP_TARGET PIP_PREFIX PIP_REQUIRE_VIRTUALENV PYTHONHOME PYTHONPATH; do
        v=$(printenv "$k" 2>/dev/null) && echo "     $k=$v"
      done
      for p in "$HOME/.config/pip/pip.conf" "$HOME/Library/Application Support/pip/pip.conf" "$HOME/.pip/pip.conf"; do
        [ -f "$p" ] && { echo "     $p:"; sed 's/^/       /' "$p"; }
      done
      rm -rf .venv
      exit 1
    fi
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
