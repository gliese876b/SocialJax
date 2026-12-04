#!/bin/bash
# IA and SVO retraining on harvest_timeout after the 2026-11-25 env fix (beams no longer block apple regrowth or
# movement; see decisions_log.md). Same hyperparameters as the old-env runs:
#   IA : outputs/2026-10-30/15-26-22 etc.  im_type=ia, im_alpha=5, im_beta=0.05, im_gamma=0.99, im_lambda=0.9
#   SVO: outputs/2026-11-05/09-28-06 etc.  YAML svo block with im_w=2.0 (ideal angle 45, im_gamma 0.99, im_lambda 0.9)
# Everything else is the YAML default (identical to the old runs' resolved configs).
#
# Usage (from the repo root), jobs run one after another:
#   nohup bash run_im_beamfix.sh ia:42 svo:42 ia:52 > logs/im_beamfix_launcher.log 2>&1 &
# Optional: DEADLINE="2026-11-27 09:00" and HOURS_PER_RUN (default 5.5); a job is not started if it would not
# finish before DEADLINE. Re-run later with the remaining jobs to resume.
export PYTHONPATH=./socialjax:$PYTHONPATH
mkdir -p logs
HOURS_PER_RUN=${HOURS_PER_RUN:-5.5}
IA_OVR=('~ENV_KWARGS.intrinsic_motivation'
        '+ENV_KWARGS.intrinsic_motivation={im_type:ia,im_alpha:5,im_beta:0.05,im_gamma:0.99,im_lambda:0.9}')
SVO_OVR=('ENV_KWARGS.intrinsic_motivation.im_w=2.0')
for job in "$@"; do
  algo=${job%%:*}; s=${job##*:}
  if [ -n "$DEADLINE" ]; then
    end_est=$(( $(date +%s) + $(python -c "print(int($HOURS_PER_RUN*3600))") ))
    if [ $end_est -gt $(date -d "$DEADLINE" +%s) ]; then
      echo "$(date -Is) not starting $job: would end after $DEADLINE"; continue
    fi
  fi
  case $algo in ia) ovr=("${IA_OVR[@]}");; svo) ovr=("${SVO_OVR[@]}");; *) echo "unknown job $job"; continue;; esac
  log=logs/${algo}_beamfix_seed_${s}.log
  echo "branch $(git rev-parse --abbrev-ref HEAD) HEAD $(git rev-parse --short HEAD) (uncommitted env fix); start $(date -Is)" > $log
  echo "$(date -Is) start $job"
  python -u algorithms/IPPO/ippo_cnn_lstm_harvest_timeout.py SEED=$s "${ovr[@]}" >> $log 2>&1 \
    || echo "${algo}_beamfix seed $s FAILED"
  echo "end $(date -Is)" >> $log
  echo "$(date -Is) end $job"
  echo "$(ls -td wandb/offline-run-* | head -1)  ${algo}_beamfix seed=$s" >> logs/run_index.txt
done
