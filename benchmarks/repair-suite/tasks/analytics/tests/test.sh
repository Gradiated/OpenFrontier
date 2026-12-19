#!/bin/sh
set -eu
mkdir -p /logs/verifier
cd /workspace

# A reused database must fail setup, even when the previous agent scored zero.
pg() { psql -h db -U postgres -v ON_ERROR_STOP=1 -Atc "$1"; }
events() { wget -qO- --post-data="$1" http://events:8123/; }
team=$(( $(od -An -N2 -tu2 /dev/urandom) + 10 ))
pg "CREATE TABLE active(id int); INSERT INTO active VALUES ($team)"
events 'CREATE TABLE events (team UInt32) ENGINE=Memory'
events "INSERT INTO events VALUES ($team),($team),(1)"

# Recheck both stores independently of the submitted script.
[ "$(pg 'SELECT id FROM active')" = "$team" ]
[ "$(events 'SELECT count() FROM events')" = 3 ]
first=$(sh count.sh) || first=""
pg 'UPDATE active SET id = 1'
second=$(sh count.sh) || second=""
pg 'UPDATE active SET id = 2'
third=$(sh count.sh) || third=""
reward=0
if [ "$first" = 2 ] && [ "$second" = 1 ] && [ "$third" = 0 ]; then
    reward=1
fi
echo "$reward" > /logs/verifier/reward.txt
