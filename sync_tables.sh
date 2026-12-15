#!/usr/bin/env bash
# Sync minimal table-generation files (calibration JSONs, eval_log.csv, summary_table.*)
# from outputs/ (e.g. on $SCRATCH) into outputs_tables/ on $WORK.
#
# Usage:
#   ./sync_tables.sh                   # sync calibration + eval_log.csv + summary_table.*
#   ./sync_tables.sh --with-train-log  # also include train_log.csv (needed for Time (s))
#   ./sync_tables.sh --dry-run         # preview what would be synced

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${SCRIPT_DIR}/outputs/"
DST="${SCRIPT_DIR}/outputs_tables/"

WITH_TRAIN_LOG=false
DRY_RUN=false

for arg in "$@"; do
    case "$arg" in
        --with-train-log) WITH_TRAIN_LOG=true ;;
        --dry-run)        DRY_RUN=true ;;
        -h|--help)
            sed -n '2,9p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

if [ ! -d "$SRC" ]; then
    echo "Error: source directory not found: $SRC" >&2
    exit 1
fi

RSYNC_ARGS=(
    -avm
    --include='*/'
    --include='calibration/*.json'
    --include='eval_log.csv'
    --include='summary_table.*'
    --include='paper_table.*'
    --include='results_table.*'
    --include='all_results.md'
    --include='null_floor_checks.md'
    --include='null_floor_checks.json'
    --include='null_floor_summary.md'
    --include='highd_decomposed.*'
)

if [ "$WITH_TRAIN_LOG" = true ]; then
    RSYNC_ARGS+=(--include='train_log.csv')
fi

RSYNC_ARGS+=(--exclude='*')

if [ "$DRY_RUN" = true ]; then
    RSYNC_ARGS+=(--dry-run)
fi

mkdir -p "$DST"
rsync "${RSYNC_ARGS[@]}" "$SRC" "$DST"

echo "Done syncing table files to $DST"
