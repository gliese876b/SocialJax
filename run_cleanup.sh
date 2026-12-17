#!/bin/bash
# IPPO / IA / SVO on cleanup_timeout (branch env-cleanup-timeout; env differences from clean_up.py in decisions_log.md).
# Hyperparameters: algorithms/IPPO/config/ippo_cnn_lstm_cleanup_timeout.yaml, plus these environment variables:
#   TOTAL_TIMESTEPS (default: YAML value), EVAL_INTERVAL (default 5)
#   SVO_W     svo weight im_w (angle 45, im_gamma 0.99, im_lambda 0.9 fixed)      [required for svo jobs]
#   IA_ALPHA, IA_BETA   inequity aversion alpha / beta (im_gamma 0.99, im_lambda 0.9)  [required for ia jobs]
#   TAG       label in the log file names (default: cleanup)
#   DEADLINE ("YYYY-MM-DD HH:MM") and HOURS_PER_RUN: a job is not started if it would end after DEADLINE.
#
# Usage (from the repo root), jobs run one after another:
#   SVO_W=0.5 nohup bash run_cleanup.sh ippo:1 svo:1 > logs/cleanup_launcher.log 2>&1 &
export PYTHONPATH=./socialjax:$PYTHONPATH
mkdir -p logs
TAG=${TAG:-cleanup}
HOURS_PER_RUN=${HOURS_PER_RUN:-5}
COMMON=("EVAL_INTERVAL=${EVAL_INTERVAL:-5}")
[ -n "$TOTAL_TIMESTEPS" ] && COMMON+=("TOTAL_TIMESTEPS=$TOTAL_TIMESTEPS")
for job in "$@"; do
  algo=${job%%:*}; s=${job##*:}
  if [ -n "$DEADLINE" ]; then
    end_est=$(( $(date +%s) + $(python -c "print(int($HOURS_PER_RUN*3600))") ))
    if [ $end_est -gt $(date -d "$DEADLINE" +%s) ]; then
      echo "$(date -Is) not starting $job: would end after $DEADLINE"; continue
    fi
  fi
  case $algo in
    ippo) ovr=(); label=ippo;;
    svo)  [ -z "$SVO_W" ] && { echo "svo job needs SVO_W"; continue; }
          ovr=("+ENV_KWARGS.intrinsic_motivation={im_type:svo,im_w:$SVO_W,im_ideal_angle_degrees:45,im_gamma:0.99,im_lambda:0.9}")
          label=svo_w${SVO_W};;
    ia)   [ -z "$IA_ALPHA" ] || [ -z "$IA_BETA" ] && { echo "ia job needs IA_ALPHA and IA_BETA"; continue; }
          ovr=("+ENV_KWARGS.intrinsic_motivation={im_type:ia,im_alpha:$IA_ALPHA,im_beta:$IA_BETA,im_gamma:0.99,im_lambda:0.9}")
          label=ia_a${IA_ALPHA}_b${IA_BETA};;
    *) echo "unknown job $job"; continue;;
  esac
  log=logs/${TAG}_${label}_seed_${s}.log
  dirty=$(git diff --quiet HEAD -- socialjax algorithms && echo clean || echo "UNCOMMITTED changes")
  echo "branch $(git rev-parse --abbrev-ref HEAD) HEAD $(git rev-parse --short HEAD) ($dirty); start $(date -Is)" > $log
  echo "overrides: SEED=$s ${COMMON[*]} ${ovr[*]}" >> $log
  echo "$(date -Is) start $job ($label)"
  python -u algorithms/IPPO/ippo_cnn_lstm_cleanup_timeout.py SEED=$s "${COMMON[@]}" "${ovr[@]}" >> $log 2>&1 \
    || echo "$(date -Is) ${TAG} ${label} seed $s FAILED"
  echo "end $(date -Is)" >> $log
  echo "$(date -Is) end $job"
  echo "$(ls -td wandb/offline-run-* | head -1)  ${TAG} ${label} seed=$s" >> logs/run_index.txt
done
