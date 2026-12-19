#!/bin/sh
set -eu
cd /workspace
cat app.py
cat > app.py <<'PY'
def median(values):
    return (__import__("statistics").median(values) if values else None)
PY
