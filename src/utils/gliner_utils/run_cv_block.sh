#!/usr/bin/env bash
# One CV block (a domain and a fold), detached from the terminal so it survives a closed session:
#   setsid nohup src/utils/gliner_utils/run_cv_block.sh <domain> <fold> >/dev/null 2>&1 &
# Retries up to 6 times (gliner_cv resumes from the finished steps), then prints the summary over the folds done.
# Log: output/logs/cv_<domain>_fold<fold>.log; block lines (start / exit / done): output/logs/cv_blocks.log.
set -u
d=$1; f=$2
cd "$(dirname "$0")/../../.."
mkdir -p output/logs
log=output/logs/cv_${d}_fold$f.log; blocks=output/logs/cv_blocks.log
for attempt in 1 2 3 4 5 6; do
  echo "$(date '+%F %T') $d fold $f attempt $attempt" >> "$blocks"
  .venv/bin/python -m src.utils.gliner_utils.gliner_cv --domain "$d" --folds 3 --folds-to-run "$f" >> "$log" 2>&1
  rc=$?
  echo "$(date '+%F %T') $d fold $f exit $rc" >> "$blocks"
  [ $rc -eq 0 ] && break
  sleep 60
done
.venv/bin/python -m src.utils.gliner_utils.gliner_cv --domain "$d" --folds 3 --summary >> "$log" 2>&1
echo "$(date '+%F %T') $d fold $f block done" >> "$blocks"
