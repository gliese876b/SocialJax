#!/bin/bash
# Experiment C (decisions_log 2026-12-15): learned vs learned populations, pair mode of harvest_mixed_learned.py.
# A = slots 0..k-1 (k = number of A agents), B = the rest; same-seed runs paired; then the mixed analysis.
# Usage (repo root): nohup bash run_mixed_pairs.sh > logs/mixed_pairs_launcher_<date>.log 2>&1 &
#   DEVICE=cpu runs on the CPU; default gpu. PAIRS="ippo:ia" restricts the jobs.
export PYTHONPATH=.:./socialjax:$PYTHONPATH
[ "${DEVICE:-gpu}" = cpu ] && export JAX_PLATFORMS=cpu
OUT=wandb/harvest__mixed_pairs
declare -A COND=([ippo]=ippo [ia]=ippo_w_ia [svo]=ippo_w_svo)
PAIRS=${PAIRS:-"ippo:ia ippo:svo ia:svo"}
mkdir -p logs $OUT
for p in $PAIRS; do
  A=${p%%:*}; B=${p#*:}; d=$OUT/${A}_vs_${B}; log=logs/mixed_pairs_${A}_vs_${B}.log
  dirty=$(git diff --quiet HEAD -- socialjax algorithms fixed_policy && echo clean || echo "UNCOMMITTED changes")
  echo "branch $(git rev-parse --abbrev-ref HEAD) HEAD $(git rev-parse --short HEAD) ($dirty); device ${DEVICE:-gpu}; start $(date -Is)" > $log
  echo "$(date -Is) start $p"
  python -u fixed_policy/harvest_mixed_learned.py --runs wandb/harvest__obsfix/${COND[$B]} --label $B \
      --other-runs wandb/harvest__obsfix/${COND[$A]} --other-label $A --out $d >> $log 2>&1 || echo "$(date -Is) $p FAILED"
  python -u harvest_mixed_population.py $d --a $A --b $B --no-usetex >> $log 2>&1 || echo "$(date -Is) $p analysis FAILED"
  echo "end $(date -Is)" >> $log; echo "$(date -Is) end $p"
done
