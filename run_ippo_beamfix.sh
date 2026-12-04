#!/bin/bash
# Plain IPPO (no intrinsic motivation) on harvest_timeout after the 2026-11-25 env fix (beams no longer block apple
# regrowth or movement; see decisions_log.md). Same config as the 2026-11-02 IPPO runs (outputs/2026-11-02/15-44-41):
# the YAML defaults minus the intrinsic_motivation block. Run sequentially, from the repo root, e.g.
#   nohup bash run_ippo_beamfix.sh > logs/ippo_beamfix_launcher.log 2>&1 &
export PYTHONPATH=./socialjax:$PYTHONPATH
mkdir -p logs
for s in 42 52 62 72 82; do
  log=logs/ippo_beamfix_seed_${s}.log
  echo "branch $(git rev-parse --abbrev-ref HEAD) HEAD $(git rev-parse --short HEAD) (uncommitted env fix); start $(date -Is)" > $log
  python -u algorithms/IPPO/ippo_cnn_lstm_harvest_timeout.py SEED=$s '~ENV_KWARGS.intrinsic_motivation' >> $log 2>&1 \
    || echo "ippo_beamfix seed $s FAILED"
  echo "end $(date -Is)" >> $log
  echo "$(ls -td wandb/offline-run-* | head -1)  ippo_beamfix seed=$s" >> logs/run_index.txt
done
