#!/bin/bash
# Runs tools/train_everyday.py in chunks: each run saves and exits after 800 steps (code 3) and the next resumes,
# which keeps PyTorch's MPS graph cache from filling memory on Apple GPUs. Extra arguments are passed through.
cd "$(dirname "$0")/.." || exit 1
while true; do
  .venv/bin/python -u tools/train_everyday.py --steps-per-run 800 "$@"
  code=$?
  [ $code -eq 3 ] || break
done
find . -name '._*' -not -path './.venv/*' -delete
exit $code
