#!/usr/bin/env bash
# Run TPC-C against the live MySQL instance configured in config.yaml.
# Requires tpcc-mysql installed at $TPCC_HOME (default /opt/tpcc-mysql).

set -euo pipefail

HOST="${MYSQL_HOST:-localhost}"
PORT="${MYSQL_PORT:-3306}"
USER="${MYSQL_USER:-root}"
PASS="${MYSQL_PASS:-}"
DB="${MYSQL_DB:-tpcc}"
WAREHOUSES="${TPCC_WAREHOUSES:-10}"
THREADS="${TPCC_THREADS:-32}"
DURATION="${TPCC_DURATION:-60}"
TPCC_HOME="${TPCC_HOME:-/opt/tpcc-mysql}"

if [ ! -x "${TPCC_HOME}/tpcc_start" ]; then
    echo "tpcc-mysql not found at ${TPCC_HOME}; install via:" >&2
    echo "  git clone https://github.com/Percona-Lab/tpcc-mysql && cd tpcc-mysql/src && make" >&2
    exit 1
fi

"${TPCC_HOME}/tpcc_start" \
    -h "${HOST}" -P "${PORT}" -d "${DB}" \
    -u "${USER}" -p "${PASS}" \
    -w "${WAREHOUSES}" -c "${THREADS}" \
    -r 10 -l "${DURATION}"
