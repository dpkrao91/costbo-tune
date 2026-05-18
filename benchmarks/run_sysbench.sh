#!/usr/bin/env bash
# Run sysbench oltp_read_write workload against MySQL.
set -euo pipefail

HOST="${MYSQL_HOST:-localhost}"
PORT="${MYSQL_PORT:-3306}"
USER="${MYSQL_USER:-root}"
PASS="${MYSQL_PASS:-}"
DB="${MYSQL_DB:-sbtest}"
THREADS="${SB_THREADS:-16}"
DURATION="${SB_DURATION:-60}"
TABLES="${SB_TABLES:-10}"
TABLE_SIZE="${SB_TABLE_SIZE:-100000}"

if ! command -v sysbench >/dev/null 2>&1; then
    echo "sysbench not installed. apt-get install sysbench" >&2
    exit 1
fi

# Prepare (idempotent on retry; --force-truncate ensures clean state).
sysbench oltp_read_write \
    --mysql-host="${HOST}" --mysql-port="${PORT}" \
    --mysql-user="${USER}" --mysql-password="${PASS}" \
    --mysql-db="${DB}" \
    --tables="${TABLES}" --table-size="${TABLE_SIZE}" \
    prepare || true

sysbench oltp_read_write \
    --mysql-host="${HOST}" --mysql-port="${PORT}" \
    --mysql-user="${USER}" --mysql-password="${PASS}" \
    --mysql-db="${DB}" \
    --tables="${TABLES}" --table-size="${TABLE_SIZE}" \
    --threads="${THREADS}" --time="${DURATION}" \
    --report-interval=10 \
    run
