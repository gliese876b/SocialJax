#!/bin/bash
# IPPO / IA / SVO on harvest_timeout after the 2026-12-04 env fixes (commit bd7e56b on branch env-harvest-fixes:
# respawn collisions, PRNG key reuse, endangered-opportunity mask; see decisions_log.md). Supersedes harvest__beamfix.
# Hyperparameters as run_ippo_beamfix.sh / run_im_beamfix.sh (YAML defaults), except EVAL_INTERVAL=5 instead of 2
# (training-time evals only feed learning curves; the reported φ comes from re-evaluating the final params).
#   IPPO: no intrinsic motivation
#   IA  : im_type=ia, im_alpha=5, im_beta=0.05, im_gamma=0.99, im_lambda=0.9
#   SVO : YAML svo block with im_w=2.0 (ideal angle 45, im_gamma 0.99, im_lambda 0.9)
#
# Usage (from the repo root), jobs run one after another:
#   nohup bash run_harvest_fixes.sh ippo:42 ia:42 svo:42 ... > logs/harvest_fixes_launcher.log 2>&1 &
# Optional: DEADLINE="2026-12-07 08:00" and HOURS_PER_RUN (default 5.5); a job is not started if it would not
# finish before DEADLINE. Re-run later with the remaining jobs to resume.
export PYTHONPATH=./socialjax:$PYTHONPATH
mkdir -p logs
HOURS_PER_RUN=${HOURS_PER_RUN:-5.5}
TAG=${TAG:-fixes}   # run tag for log names / run_index (e.g. TAG=obsfix for the 2026-12-11 rerun)
COMMON=('EVAL_INTERVAL=5')
# The YAML default is plain IPPO since 2026-12-09 (before: an svo block that IPPO/IA removed with '~');
# the resulting configs are the same as in the 2026-12-04 runs.
IPPO_OVR=()
IA_OVR=('+ENV_KWARGS.intrinsic_motivation={im_type:ia,im_alpha:5,im_beta:0.05,im_gamma:0.99,im_lambda:0.9}')
SVO_OVR=('+ENV_KWARGS.intrinsic_motivation={im_type:svo,im_w:2.0,im_ideal_angle_degrees:45,im_gamma:0.99,im_lambda:0.9}')
for job in "$@"; do
  algo=${job%%:*}; s=${job##*:}
  if [ -n "$DEADLINE" ]; then
    end_est=$(( $(date +%s) + $(python -c "print(int($HOURS_PER_RUN*3600))") ))
    if [ $end_est -gt $(date -d "$DEADLINE" +%s) ]; then
      echo "$(date -Is) not starting $job: would end after $DEADLINE"; continue
    fi
  fi
  case $algo in ippo) ovr=("${IPPO_OVR[@]}");; ia) ovr=("${IA_OVR[@]}");; svo) ovr=("${SVO_OVR[@]}");;
                *) echo "unknown job $job"; continue;; esac
  log=logs/${algo}_${TAG}_seed_${s}.log
  dirty=$(git diff --quiet HEAD -- socialjax algorithms && echo clean || echo "UNCOMMITTED changes")
  echo "branch $(git rev-parse --abbrev-ref HEAD) HEAD $(git rev-parse --short HEAD) ($dirty); start $(date -Is)" > $log
  echo "overrides: SEED=$s ${COMMON[*]} ${ovr[*]}" >> $log
  echo "$(date -Is) start $job"
  python -u algorithms/IPPO/ippo_cnn_lstm_harvest_timeout.py SEED=$s "${COMMON[@]}" "${ovr[@]}" >> $log 2>&1 \
    || echo "$(date -Is) ${algo}_${TAG} seed $s FAILED"
  echo "end $(date -Is)" >> $log
  echo "$(date -Is) end $job"
  echo "$(ls -td wandb/offline-run-* | head -1)  ${algo}_${TAG} seed=$s" >> logs/run_index.txt
done
