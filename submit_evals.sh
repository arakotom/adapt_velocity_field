#!/bin/bash
# Submit all synthetic (B-G, plus N-P if present) and real-data (H-M) evaluations on SLURM,
# followed by combined cross-benchmark summary jobs via afterok dependencies.
#
# Usage:
#   bash submit_evals.sh              # submit all evals (incremental cache for B-G/N-P)
#   bash submit_evals.sh --recompute  # force recompute B-G/N-P from .npy files
#   bash submit_evals.sh --dry-run    # preview sbatch commands without submitting

set -euo pipefail

DRY_RUN=0
RECOMPUTE_FLAG=""

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --recompute) RECOMPUTE_FLAG="--recompute" ;;
    *)
      echo "Unknown argument: $arg" >&2
      echo "Usage: bash submit_evals.sh [--dry-run] [--recompute]" >&2
      exit 1
      ;;
  esac
done

mkdir -p logs

submit() {
  local job_name="$1"
  local dep="$2"
  shift 2

  local cmd=(sbatch --parsable --time=03:00:00 --job-name="${job_name}")
  if [[ -n "${dep}" ]]; then
    cmd+=(--dependency="afterok:${dep}")
  fi
  cmd+=(slurm_expe.slurm "$@")

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] ${cmd[*]}" >&2
    echo "DRY_${job_name}"
  else
    local jid
    jid="$("${cmd[@]}")"
    # Strip optional cluster suffix (jobid;cluster)
    jid="${jid%%;*}"
    echo "Submitted ${job_name} -> Job ID ${jid}${dep:+ (after ${dep})}" >&2
    echo "${jid}"
  fi
}

# ---------------------------------------------------------------------------
# 1. Synthetic benchmarks (B, C, G, F, D, E) — parallel per experiment
# ---------------------------------------------------------------------------
SYNTH_IDS=()
for EXP in B C G F D E; do
  if [[ -d "outputs/${EXP}" ]]; then
    if [[ -n "${RECOMPUTE_FLAG}" ]]; then
      jid=$(submit "eval_exp${EXP}" "" experiments/build_results.py --exps "${EXP}" "${RECOMPUTE_FLAG}")
    else
      jid=$(submit "eval_exp${EXP}" "" experiments/build_results.py --exps "${EXP}")
    fi
    SYNTH_IDS+=("${jid}")
  else
    echo "Skipping Exp ${EXP} (outputs/${EXP} not found)" >&2
  fi
done

if [[ "${#SYNTH_IDS[@]}" -gt 0 ]]; then
  SYNTH_DEP=$(IFS=:; echo "${SYNTH_IDS[*]}")
  submit "eval_synth_summary" "${SYNTH_DEP}" experiments/build_results.py --exps B C G F D E --from-csv >/dev/null
fi

# ---------------------------------------------------------------------------
# 2. Optional 2D stress-test benchmarks (N, O, P) — only if outputs exist
# ---------------------------------------------------------------------------
STRESS_EXPS=()
STRESS_IDS=()
for EXP in N O P; do
  if [[ -d "outputs/${EXP}" ]]; then
    STRESS_EXPS+=("${EXP}")
    if [[ -n "${RECOMPUTE_FLAG}" ]]; then
      jid=$(submit "eval_exp${EXP}" "" experiments/build_results.py --exps "${EXP}" "${RECOMPUTE_FLAG}")
    else
      jid=$(submit "eval_exp${EXP}" "" experiments/build_results.py --exps "${EXP}")
    fi
    STRESS_IDS+=("${jid}")
  fi
done

if [[ "${#STRESS_IDS[@]}" -gt 0 ]]; then
  STRESS_DEP=$(IFS=:; echo "${STRESS_IDS[*]}")
  submit "eval_stress_summary" "${STRESS_DEP}" experiments/build_results.py --exps "${STRESS_EXPS[@]}" --from-csv >/dev/null
fi

# ---------------------------------------------------------------------------
# 3. Real-data benchmarks (H, I, J: MNIST; K, L: FFHQ-ALAE; M: ALDP)
# ---------------------------------------------------------------------------
REAL_IDS=()
for EXP in H I J; do
  if [[ -d "outputs/${EXP}" ]]; then
    jid=$(submit "eval_exp${EXP}" "" experiments/eval_mnist_pca.py --exps "${EXP}")
    REAL_IDS+=("${jid}")
  else
    echo "Skipping Exp ${EXP} (outputs/${EXP} not found)" >&2
  fi
done

for EXP in K L; do
  if [[ -d "outputs/${EXP}" ]]; then
    jid=$(submit "eval_exp${EXP}" "" experiments/ffhq_alae/eval_ffhq_alae.py --exps "${EXP}")
    REAL_IDS+=("${jid}")
  else
    echo "Skipping Exp ${EXP} (outputs/${EXP} not found)" >&2
  fi
done

if [[ -d "outputs/M" ]]; then
  jid=$(submit "eval_expM" "" experiments/aldp/eval_aldp.py --exps M)
  REAL_IDS+=("${jid}")
else
  echo "Skipping Exp M (outputs/M not found)" >&2
fi

if [[ "${#REAL_IDS[@]}" -gt 0 ]]; then
  REAL_DEP=$(IFS=:; echo "${REAL_IDS[*]}")
  submit "eval_real_summary" "${REAL_DEP}" experiments/build_real_results.py >/dev/null
fi

echo ""
echo "Done. Monitor with: squeue -u \$USER"
