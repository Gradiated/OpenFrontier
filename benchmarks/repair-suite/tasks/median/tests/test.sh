#!/bin/sh
set -eu
mkdir -p /logs/verifier
cd /workspace
if python -I /tests/check.py; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
