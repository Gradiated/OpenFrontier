#!/bin/sh
set -eu
cd /workspace
cat app.py
cat > app.py <<'PY'
def units(items):
    return sum(n for n in items if n > 0)
PY
