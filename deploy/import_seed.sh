#!/usr/bin/env bash
# Load a seed_pairs.sql produced by export_seed.py into the instance database.
# Run AFTER predm-snapshot has completed, so the schema exists.
set -euo pipefail

SQL="${1:-seed_pairs.sql}"
DB="${DB_PATH:-/data/markets.db}"

[ -f "$SQL" ] || { echo "no such file: $SQL" >&2; exit 1; }
[ -f "$DB" ]  || { echo "database not initialised yet: $DB (run predm-snapshot first)" >&2; exit 1; }

sqlite3 "$DB" < "$SQL"
echo "loaded $SQL into $DB" >&2
sqlite3 "$DB" "SELECT 'watched_pairs', count(*) FROM watched_pairs UNION ALL SELECT 'arbitrage_pairs', count(*) FROM arbitrage_pairs;"
