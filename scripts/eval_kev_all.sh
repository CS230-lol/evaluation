#!/bin/zsh
# Run one fine-tuned Kev model on the test sets (default: all in config/datasets.json) with each test set's own toxic
# question (config/datasets.json) and only that question (--toxic_only), fp32, one message at a time. Run on the GPU machine, with the kev
# environment's Python. Nothing runs without --confirmed: first show the plan to the model's owner and get a yes.
#
#   zsh scripts/eval_kev_all.sh <model>                          # print the plan only (no GPU job)
#   zsh scripts/eval_kev_all.sh <model> --smoke                  # plan a 20-message smoke test
#   zsh scripts/eval_kev_all.sh <model> [--smoke] [--datasets lol conda] --confirmed   # run, after the owner said yes
#   PYTHON=/path/to/kev/.venv/bin/python zsh scripts/eval_kev_all.sh ...
#
# Resumable: rerunning skips finished messages. Logs: logs/<model>.log.
cd "${0:A:h}/.." || exit 1
model=$1; shift 2>/dev/null
[[ -n $model && $model != --* ]] || { echo "usage: zsh scripts/eval_kev_all.sh <model> [--smoke] [--datasets ...] [--confirmed]" >&2; exit 2; }
smoke=0; confirmed=0; datasets=()
while (( $# )); do
  case $1 in
    --smoke) smoke=1 ;;
    --confirmed) confirmed=1 ;;
    --datasets) shift; while (( $# )) && [[ $1 != --* ]]; do datasets+=($1); shift; done; continue ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
py=${PYTHON:-python}
plan_args=(--model $model); (( smoke )) && plan_args+=(--smoke); (( ${#datasets} )) && plan_args+=(--datasets $datasets)

$py plan_kev_eval.py $plan_args || { echo "fix the problems above first; nothing was run" >&2; exit 1; }
if (( ! confirmed )); then
  echo "\nNOT RUN: show this plan to the model's owner. Rerun with --confirmed only after they say yes." >&2; exit 3
fi
$py -c "import kev, torch; assert torch.cuda.is_available(), 'no CUDA GPU'" || {
  echo "needs the kev package and a CUDA GPU: use the kev environment's Python (PYTHON=...)" >&2; exit 1; }

mkdir -p logs
if (( smoke )); then
  run_sets=($($py -c "from common import model_spec; s = model_spec('$model'); print(s.get('smoke_dataset') or s['dataset'])")); extra=(--limit 20)
else
  (( ${#datasets} )) && run_sets=($datasets) || run_sets=($($py -c "from common import config; print(' '.join(config('datasets')))"))
  extra=()
fi
echo "=== $(date -u +%FT%TZ) confirmed by owner: $model on ${run_sets[*]}$( (( smoke )) && echo ' (smoke test)')" >> logs/$model.log
for d in $run_sets; do
  echo "=== $(date -u +%FT%TZ) $model on $d" | tee -a logs/$model.log
  $py run.py --model $model --dataset $d --toxic_only $extra 2>&1 | tee -a logs/$model.log
  (( ${pipestatus[1]} == 0 )) || { echo "!!! $model on $d failed; see logs/$model.log" >&2; exit 1; }
done
if (( smoke )); then
  echo "\nSmoke test done. Next: zsh scripts/eval_kev_all.sh $model   (prints the full-run plan with this model's measured speed)"
else
  $py matrix.py --models $model | tee -a logs/$model.log
fi
