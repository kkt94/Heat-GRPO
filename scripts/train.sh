#!/bin/bash
# Train one policy with Heat-GRPO or a baseline on one rubric benchmark.
#
# Required:
#   VERL_DIR   verl checkout at commit e0031631 with verl_patch/verl-e0031631-heat-grpo.patch applied
#   POLICY     policy model (HF id or path), e.g. Qwen/Qwen3-1.7B
#   DATASET    healthbench | beavertails | rar_science | rar_medicine
# Method (ARM):
#   heat          Heat-GRPO, annealed horizon  sigma_H = sigma_1 * sqrt(T - t)
#   heat_static   Heat-GRPO with a fixed bandwidth  sigma_H = HEAT_FIXED_SIGMA
#   heat_linear   linear margin score (sigma -> infinity)
#   grpo | gdpo | gd2po | gdpo_renorm | gd2po_renorm
# Optional:
#   SEED (0), DATA_DIR (./data), OUT_DIR (./checkpoints), NGPU (1), TP (1),
#   RUBRIC_JUDGE_URLS (http://127.0.0.1:8013/v1/chat/completions), HEAT_SIGMA1 (0.4047)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${VERL_DIR:?set VERL_DIR}"; : "${POLICY:?set POLICY}"; : "${DATASET:?set DATASET}"
ARM=${ARM:-heat}
SEED=${SEED:-0}
DATA_DIR=${DATA_DIR:-$REPO/data}
OUT_DIR=${OUT_DIR:-$REPO/checkpoints}
NGPU=${NGPU:-1}
TP=${TP:-1}
EPOCHS=${EPOCHS:-3}
TRAIN_BATCH=32
RUN_NAME=${RUN_NAME:-${DATASET}_$(basename "$POLICY")_${ARM}_s${SEED}}

case "$ARM" in
  heat)          ADV=heat; export HEAT_SCHEDULE=anneal ;;
  heat_static)   ADV=heat; export HEAT_SCHEDULE=static; : "${HEAT_FIXED_SIGMA:?set HEAT_FIXED_SIGMA for heat_static}" ;;
  heat_linear)   ADV=heat; export HEAT_SCHEDULE=linear ;;
  grpo)          ADV=grpo ;;
  gdpo)          ADV=rubric_gdpo ;;
  gd2po)         ADV=rubric_gd2po ;;
  gdpo_renorm)   ADV=rubric_gdpo_renorm ;;
  gd2po_renorm)  ADV=rubric_gd2po_renorm ;;
  *) echo "unknown ARM=$ARM" >&2; exit 1 ;;
esac

TRAIN_FILE=$DATA_DIR/${DATASET}_train.parquet
VAL_FILE=$DATA_DIR/${DATASET}_val.parquet
for f in "$TRAIN_FILE" "$VAL_FILE"; do [ -f "$f" ] || { echo "missing $f (see scripts/data)" >&2; exit 1; }; done

# Total optimizer steps T for the annealed horizon (the dataloader drops the last partial batch).
N_TRAIN=$(python3 -c "import pandas as pd; print(len(pd.read_parquet('$TRAIN_FILE')))")
export HEAT_TOTAL_STEPS=${HEAT_TOTAL_STEPS:-$(( N_TRAIN / TRAIN_BATCH * EPOCHS ))}
export HEAT_SIGMA1=${HEAT_SIGMA1:-0.4047}
export HEAT_FIXED_SIGMA=${HEAT_FIXED_SIGMA:-}
export HEAT_ADV_MODULE=$REPO/heat_grpo/heat_advantage.py
export RUBRIC_JUDGE_MODULE=$REPO/heat_grpo/rubric_judge.py
export RUBRIC_JUDGE_URLS=${RUBRIC_JUDGE_URLS:-http://127.0.0.1:8013/v1/chat/completions}
export RUBRIC_JUDGE_MODEL=${RUBRIC_JUDGE_MODEL:-judge}
export RUBRIC_JUDGE_TEMP=${RUBRIC_JUDGE_TEMP:-8.0}
export RUBRIC_BINARIZE=${RUBRIC_BINARIZE:-1}
export ROLLOUT_REQ_TIMEOUT=${ROLLOUT_REQ_TIMEOUT:-600}
export VERL_PG_TIMEOUT=${VERL_PG_TIMEOUT:-1200}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export RAY_USAGE_STATS_ENABLED=0
export RAY_TMPDIR=${RAY_TMPDIR:-/tmp/ray_${RUN_NAME}}
export PYTHONPATH=$VERL_DIR${PYTHONPATH:+:$PYTHONPATH}

echo "[train] run=$RUN_NAME arm=$ARM adv=$ADV policy=$POLICY data=$DATASET seed=$SEED" \
     "T=$HEAT_TOTAL_STEPS schedule=${HEAT_SCHEDULE:-none} sigma1=$HEAT_SIGMA1 fixed_sigma=${HEAT_FIXED_SIGMA:-none}"

# Environment forwarded to the Ray actors (trainer and reward-loop workers).
RAY_ENV=()
for v in HEAT_SCHEDULE HEAT_FIXED_SIGMA HEAT_SIGMA1 HEAT_TOTAL_STEPS HEAT_ADV_MODULE RUBRIC_JUDGE_MODULE \
         RUBRIC_JUDGE_URLS RUBRIC_JUDGE_MODEL RUBRIC_JUDGE_TEMP RUBRIC_BINARIZE ROLLOUT_REQ_TIMEOUT VERL_PG_TIMEOUT; do
  RAY_ENV+=("+ray_kwargs.ray_init.runtime_env.env_vars.$v='${!v:-}'")
done

cd "$VERL_DIR"
python3 -u -m verl.trainer.main_ppo \
  algorithm.adv_estimator=$ADV \
  algorithm.use_kl_in_reward=False \
  data.train_files="$TRAIN_FILE" \
  data.val_files="$VAL_FILE" \
  data.train_batch_size=$TRAIN_BATCH \
  data.max_prompt_length=1280 \
  data.max_response_length=2048 \
  data.truncation=left \
  +data.apply_chat_template_kwargs="{enable_thinking: false}" \
  reward.reward_manager.name=rubric_judge \
  actor_rollout_ref.model.path="$POLICY" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=2e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO:-4} \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.fsdp_config.param_offload=${ACTOR_OFFLOAD:-False} \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=${OPT_OFFLOAD:-False} \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.tensor_model_parallel_size=$TP \
  actor_rollout_ref.rollout.gpu_memory_utilization=${GPUMEM:-0.5} \
  actor_rollout_ref.rollout.prompt_length=1280 \
  actor_rollout_ref.rollout.response_length=2048 \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.seed=$((42 + SEED)) \
  trainer.logger='[console]' \
  trainer.project_name=heat-grpo \
  trainer.experiment_name="$RUN_NAME" \
  trainer.n_gpus_per_node=$NGPU \
  trainer.nnodes=1 \
  trainer.total_epochs=$EPOCHS \
  trainer.resume_mode=auto \
  trainer.save_freq=${SAVE_FREQ:-20} \
  trainer.test_freq=20 \
  trainer.default_local_dir="$OUT_DIR/$RUN_NAME" \
  "${RAY_ENV[@]}"
