#!/usr/bin/env bash
# Run all 22 TPC-H queries against the target DBMS, report mean and p99 ms.
set -euo pipefail

HOST="${PG_HOST:-${MYSQL_HOST:-localhost}}"
PORT="${PG_PORT:-${MYSQL_PORT:-5432}}"
USER="${PG_USER:-${MYSQL_USER:-postgres}}"
DB="${PG_DB:-tpch}"
DBMS="${DBMS:-postgres}"     # 'postgres' or 'mysql'
SCALE="${TPCH_SCALE:-10}"
QUERY_DIR="${TPCH_QUERIES:-./benchmarks/tpch_queries}"

if [ ! -d "${QUERY_DIR}" ]; then
    echo "TPC-H query directory ${QUERY_DIR} not found." >&2
    echo "Generate via dbgen / qgen from the TPC-H tools kit." >&2
    exit 1
fi

# Run each query and time it; aggregate.
python3 - <<PY
import os, time, statistics, glob
qs = sorted(glob.glob("${QUERY_DIR}/q*.sql"))
times = []
for q in qs:
    sql = open(q).read()
    t0 = time.time()
    if "${DBMS}" == "postgres":
        os.system(f'psql -h ${HOST} -p ${PORT} -U ${USER} -d ${DB} -c "$(printf "%s" "$sql")" > /dev/null')
    else:
        os.system(f'mysql -h ${HOST} -P ${PORT} -u ${USER} ${DB} -e "$(printf "%s" "$sql")" > /dev/null')
    times.append(time.time() - t0)
print(f"queries={len(times)}  mean_ms={1000*statistics.mean(times):.1f}  "
      f"p99_ms={1000*sorted(times)[int(0.99*len(times))]:.1f}")
PY
