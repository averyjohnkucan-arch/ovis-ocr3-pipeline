#!/usr/bin/env bash
# Install the tagged pipeline, matched GPU dependencies and registered OCR model.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
prefix=${OVIS_OCR3_PREFIX:-"$HOME/.local/share/ovisocr3"}
python_bin=${PYTHON:-python3.12}
case "$(uname -sm)" in
  "Linux x86_64") ;;
  *) echo "The published GPU lock targets Linux x86-64." >&2; exit 2 ;;
esac
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Supply Python 3.12 with PYTHON=/path/to/python3.12"'
mkdir -p "$prefix"
if [[ ! -x "$prefix/venv/bin/python" ]]; then
  "$python_bin" -m venv "$prefix/venv"
fi
python_bin="$prefix/venv/bin/python"
"$python_bin" -m pip install --disable-pip-version-check -r "$project/requirements-linux-x86_64.txt"
"$python_bin" -m pip install --disable-pip-version-check --no-deps "$project"
"$python_bin" -m ovisocr3_pipeline install "$@"
"$python_bin" -m ovisocr3_pipeline doctor "$@"
printf 'Converter installed at %s\n' "$prefix/venv/bin/ovisocr3"
