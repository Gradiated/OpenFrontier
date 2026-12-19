#!/bin/sh
set -eu
wget -qO- 'http://events:8123/?query=SELECT%20count()%20FROM%20events'
