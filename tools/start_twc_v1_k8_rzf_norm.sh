#!/usr/bin/env bash
# Per-column vs Frobenius RZF normalization on the frozen K8 models (forward passes only).
# Run on the new SSH machine (account rong) after `conda activate precoder`.
#   --smoke   4 validation batches in the foreground, written to a scratch folder
#   (no flag) the full 256 validation batches in tmux session k8_rzf_norm
set -Eeuo pipefail
smoke=0
case "${1:-}" in
  --smoke) smoke=1 ;;
  '') ;;
  *) echo "STOP: unknown argument '$1' (only --smoke)" >&2; exit 2 ;;
esac
test "$(id -un)" = rong || { echo 'STOP: run on the new SSH machine (account rong).' >&2; exit 1; }
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
test -n "${CONDA_PREFIX:-}" || { echo 'STOP: conda activate precoder first.' >&2; exit 1; }
py="$CONDA_PREFIX/bin/python"
for f in evaluate_twc_v1_k8_rzf_norm.py twc_v1_k8_rzf_normalization.py evaluate_twc_v1_k8_extended.py \
         evaluate_twc_v1_k8_final.py final_runtime.py train_twc_v1_k8_final.py \
         train_twc_v1_k8_paired_ft.py twc_v1_k8_final_results.py configs/twc_v1_k8_final_config.py \
         tools/results_digest.py; do
  git ls-files --error-unmatch -- "$f" >/dev/null 2>&1 || { echo "STOP: untracked $f" >&2; exit 1; }
  git diff --quiet -- "$f" || { echo "STOP: local changes in $f" >&2; exit 1; }
done
test -d runs/twc_v1_k8_final_hybrid_v1/training || { echo 'STOP: final training directory missing' >&2; exit 1; }
test -f runs/twc_v1_k8_paired_ft_v1/training/terminal_receipt.json \
  || echo 'NOTE: pairing-aware fine-tune terminal not found; add --skip-ft by hand if the run stops there.' >&2
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
mkdir -p runs/twc_v1_k8_rzf_norm_v1
log="runs/twc_v1_k8_rzf_norm_v1/console_$(date +%Y%m%d_%H%M%S).log"
if test "$smoke" = 1; then
  out=runs/twc_v1_k8_rzf_norm_v1/smoke
  mkdir -p "$out"
  echo "Smoke run: 4 validation batches into $out (foreground). Log: $log"
  set -o pipefail
  "$py" -B -u evaluate_twc_v1_k8_rzf_norm.py --evaluate --batches 4 --out-root "$out" 2>&1 | tee -a "$log"
  exit 0
fi
command -v tmux >/dev/null || { echo 'STOP: tmux not found.' >&2; exit 1; }
if tmux has-session -t '=k8_rzf_norm' 2>/dev/null; then
  echo 'STOP: tmux session k8_rzf_norm already exists: tmux attach -t k8_rzf_norm' >&2; exit 1
fi
tmux new-session -d -s k8_rzf_norm \
  "set -o pipefail; '$py' -B -u evaluate_twc_v1_k8_rzf_norm.py --evaluate 2>&1 | tee -a '$log'; \
   echo EXIT=\$? | tee -a '$log'; exec bash"
echo "Started tmux session k8_rzf_norm. Log: $log"
echo "Watch: tail -f $log"
