#!/bin/bash
# pokreni.command — dvoklik na Macu: napravi okruzenje ako ga nema, provjeri modele i digne server.
set -e
cd "$(dirname "$0")"

PY=${PY:-python3}
if [ ! -x .venv/bin/python ]; then
  echo "== pravim .venv"
  "$PY" -m venv .venv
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
