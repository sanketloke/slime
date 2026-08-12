#!/usr/bin/env bash
# Synchronous Qwen3.5-9B DPPO on pinned TMAX tasks. Run after starting a Ray
# cluster with 16 trainer GPUs and 48 rollout GPUs visible to the head node.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SLIME_DIR="${SLIME_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

: "${HF_CHECKPOINT:?set HF_CHECKPOINT to Qwen3.5-9B}"
: "${REF_MODEL_PATH:?set REF_MODEL_PATH to its slime torch-dist conversion}"
: "${PROMPT_DATA:?set PROMPT_DATA to an admitted TMAX training JSONL}"
export TMAX_ROOT="${TMAX_ROOT:-${SLIME_DIR}/third_party/tmax}"
: "${TMAX_ROOT:?set TMAX_ROOT to the pinned TMAX checkout}"
: "${TMAX_TASK_DATA_DIR:?set TMAX_TASK_DATA_DIR to prepare_data/task_data}"

source "${SLIME_DIR}/scripts/models/qwen3.5-9B.sh"

CKPT_ARGS=(
  --hf-checkpoint "${HF_CHECKPOINT}"
  --ref-load "${REF_MODEL_PATH}"
  --save "${SAVE_DIR:-${SLIME_DIR}/runs/tmax_qwen35_9b/checkpoints}"
  --save-interval 50
)

ROLLOUT_ARGS=(
  --custom-generate-function-path examples.terminalbench2_rlvr.generate.generate
  --custom-rollout-log-function-path examples.terminalbench2_rlvr.logging.add_tmax_metrics
  --prompt-data "${PROMPT_DATA}"
  --input-key prompt
  --label-key label
  --metadata-key metadata
  --rollout-shuffle
  --num-rollout "${NUM_ROLLOUT:-500}"
  --rollout-batch-size 8
  --n-samples-per-prompt 32
  --num-steps-per-rollout 1
  --global-batch-size 256
  --micro-batch-size 1
  --rollout-max-context-len 67584
  --rollout-max-response-len 65536
  --rollout-temperature 1.0
  --rollout-stop-token-ids 248046 248044
  --save-debug-rollout-data "${ROLLOUT_DUMP:-${SLIME_DIR}/runs/tmax_qwen35_9b/rollout_{rollout_id}.pt}"
)

ALGORITHM_ARGS=(
  --advantage-estimator grpo
  --disable-grpo-std-normalization
  --use-rollout-logprobs
  --loss-type custom_loss
  --custom-loss-function-path examples.terminalbench2_rlvr.loss.dppo_binary_tv_loss
  --custom-config-path "${SCRIPT_DIR}/config.yaml"
  --kl-coef 0.0
  --kl-loss-coef 0.0
  --entropy-coef 0.0
)

OPTIMIZER_ARGS=(
  --optimizer adam
  --lr 1e-6
  --lr-decay-style constant
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.98
  --clip-grad 1.0
)

PARALLEL_ARGS=(
  --tensor-model-parallel-size 2
  --sequence-parallel
  --pipeline-model-parallel-size 1
  --context-parallel-size 4
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --use-dynamic-batch-size
  --max-tokens-per-gpu 16896
  --log-probs-chunk-size 1024
)

SGLANG_ARGS=(
  --rollout-num-gpus 48
  --rollout-num-gpus-per-engine 1
  --sglang-mem-fraction-static 0.75
  --sglang-tool-call-parser qwen3_coder
  --sglang-reasoning-parser qwen3
)

MISC_ARGS=(
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
  --use-wandb
  --wandb-mode "${WANDB_MODE:-online}"
  --wandb-project "${WANDB_PROJECT:-slime-terminalbench2-rlvr}"
  --wandb-group "${WANDB_GROUP:-qwen35-9b-tmax-dppo}"
  --log-multi-turn
  --log-passrate
)

cd "${SLIME_DIR}"
python3 train.py \
  --actor-num-nodes 2 \
  --actor-num-gpus-per-node 8 \
  "${MODEL_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${ALGORITHM_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${PARALLEL_ARGS[@]}" \
  "${SGLANG_ARGS[@]}" \
  "${MISC_ARGS[@]}"
