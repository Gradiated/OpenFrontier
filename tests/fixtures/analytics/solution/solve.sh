#!/bin/sh
set -eu
cat > /workspace/count.sh <<'PATCH'
#!/bin/sh
set -eu
team=$(psql -h db -U postgres -Atc 'SELECT id FROM active')
wget -qO- "http://events:8123/?query=SELECT%20count()%20FROM%20events%20WHERE%20team=$team"
PATCH
