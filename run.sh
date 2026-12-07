#!/usr/bin/env bash
# One-command launcher for macOS / Linux.
#   bash run.sh [video]           analysis + dashboard (default video: VIDEO_SOURCE in config/config.py)
#   bash run.sh analyze [video]   analysis only
#   bash run.sh dashboard         dashboard only (uses existing logs)
#   bash run.sh zones <video>     draw machine zones on a video frame
set -e
cd "$(dirname "$0")"
PY=python3
command -v $PY >/dev/null 2>&1 || PY=python

case "${1:-}" in
  help|-h|--help) sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac

if [ ! -d .venv ]; then
  echo ">> Creating virtual environment in .venv"
  $PY -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
if [ ! -f .venv/.installed ]; then
  echo ">> Installing requirements and models (first run only)"
  pip install --upgrade pip
  pip install -r requirements.txt
  python setup.py
  touch .venv/.installed
fi

case "${1:-}" in
  analyze)   python scripts/run_activity_monitoring.py ${2:+--video "$2"} ;;
  dashboard) python scripts/run_complete_system.py --dashboard-only ;;
  zones)
    [ -z "$2" ] && { echo "Usage: bash run.sh zones <video>"; exit 1; }
    python src/utils/zone_mapper.py "$2" config/machine_zones.json ;;
  "")        python scripts/run_complete_system.py ;;
  *)         python scripts/run_complete_system.py --video "$1" ;;
esac
