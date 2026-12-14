#!/bin/zsh
set -eu
cd -- "${0:A:h}"
if [[ -x .venv/bin/python ]]; then
  py=.venv/bin/python
elif command -v python3.12 >/dev/null; then
  py=python3.12
else
  py=python3
fi
exec "$py" -m scripts.open_demo --defense "$@"
