#!/bin/bash
# Experiment B (decisions_log 2026-12-14): learned agents (final params of the obsfix runs) mixed with heuristic agents.
# For each method in {ippo, ia, svo} and heuristic in {cooperative, defective_camp_p0.25}: k = 0..10 heuristic agents,
# every seed present in wandb/harvest__obsfix/<cond>, 10 pseudo-checkpoints x 5 episodes; then the mixed analysis.
# Usage (repo root): nohup bash run_mixed_learned.sh > logs/mixed_learned_launcher_<date>.log 2>&1 &
#   DEVICE=cpu (default) runs on the CPU (JAX_PLATFORMS=cpu), e.g. next to a training run on the GPU; DEVICE=gpu otherwise.
#   JOBS="ia:cooperative svo:defective_camp_p0.25" restricts the jobs.
export PYTHONPATH=.:./socialjax:$PYTHONPATH
[ "${DEVICE:-cpu}" = cpu ] && export JAX_PLATFORMS=cpu
OUT=wandb/harvest__mixed_learned
declare -A COND=([ippo]=ippo [ia]=ippo_w_ia [svo]=ippo_w_svo)
JOBS=${JOBS:-"ippo:cooperative ippo:defective_camp_p0.25 ia:cooperative ia:defective_camp_p0.25 svo:cooperative svo:defective_camp_p0.25"}
mkdir -p logs $OUT
for job in $JOBS; do
  m=${job%%:*}; h=${job#*:}; d=$OUT/${m}_vs_${h}; log=logs/mixed_learned_${m}_vs_${h}.log
  dirty=$(git diff --quiet HEAD -- socialjax algorithms fixed_policy && echo clean || echo "UNCOMMITTED changes")
  echo "branch $(git rev-parse --abbrev-ref HEAD) HEAD $(git rev-parse --short HEAD) ($dirty); device ${DEVICE:-cpu}; start $(date -Is)" > $log
  echo "$(date -Is) start $job"
  python -u fixed_policy/harvest_mixed_learned.py --runs wandb/harvest__obsfix/${COND[$m]} --label $m --heuristic $h \
      --out $d >> $log 2>&1 || echo "$(date -Is) $job FAILED"
  python -u harvest_mixed_population.py $d --a $h --b $m --no-usetex >> $log 2>&1 || echo "$(date -Is) $job analysis FAILED"
  echo "end $(date -Is)" >> $log; echo "$(date -Is) end $job"
done
