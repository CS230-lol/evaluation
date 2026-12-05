#!/bin/zsh
# Full evaluations (each test set's own toxic question, config/datasets.json) as independent low/high effort processes.
# Usage: zsh scripts/launch_gpt_oss.sh [low|high|both]
set -eu
cd "${0:A:h}/.."
export PATH="$HOME/.local/bin:$PATH"
export AWS_PROFILE=${AWS_PROFILE:-cs230} AWS_REGION=${AWS_REGION:-us-east-2}
requested_mode=${1:-both}
case $requested_mode in
  low|high|both) ;;
  *) print -u2 'Usage: zsh scripts/launch_gpt_oss.sh [low|high|both]'; exit 2 ;;
esac
if ! command -v aws >/dev/null; then
  print -u2 'AWS CLI was not found on PATH'; exit 1
fi
if ! aws sts get-caller-identity >/dev/null 2>&1; then
  print -u2 "AWS credentials missing or expired: run aws login --profile $AWS_PROFILE --region $AWS_REGION"; exit 1
fi
.venv/bin/python - "$requested_mode" <<'PY'
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path.cwd()
logs = root / 'logs'
logs.mkdir(exist_ok=True)
worker = '''
set -eu
for dataset in gametox lol jigsaw conda; do
  print -r -- "=== $(date -u +%FT%TZ) $dataset effort $2"
  .venv/bin/python -u run.py --model gpt-oss-120b --dataset "$dataset" --reasoning "$1" --concurrency 8 --max_cost 5
done
print -r -- "=== $(date -u +%FT%TZ) job finished"
'''
for effort, mode in [('low', 'off'), ('high', 'on')]:
    if sys.argv[1] not in ('both', effort):
        continue
    pid_path = logs / f'gpt-oss-120b-effort-{effort}.pid'
    if pid_path.exists():
        try:
            os.kill(int(pid_path.read_text().strip()), 0)
        except (ProcessLookupError, ValueError):
            pass
        else:
            print(f'effort {effort} already running; not launching a duplicate', flush=True)
            continue
    log_path = logs / f'gpt-oss-120b-effort-{effort}.log'
    with log_path.open('a') as log:
        command = ['/bin/zsh', '-c', worker, 'gpt-oss-evaluation', mode, effort]
        if Path('/usr/bin/caffeinate').exists():
            command = ['/usr/bin/caffeinate', '-i', *command]
        process = subprocess.Popen(
            command,
            cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_path.write_text(f'{process.pid}\n')
    stamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
    message = f'{stamp} effort {effort} pid {process.pid} log {log_path.relative_to(root)}'
    with (logs / 'jobs.txt').open('a') as journal:
        journal.write(message + '\n')
    print(message, flush=True)
PY
