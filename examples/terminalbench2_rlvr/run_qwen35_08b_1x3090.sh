#!/usr/bin/env bash
# One-GPU integration run. This is a systems smoke for the real free-form
# SGLang -> TMAX Docker -> verifier -> DPPO path, not a quality experiment.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SLIME_DIR="${SLIME_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

: "${HF_CHECKPOINT:?set HF_CHECKPOINT to Qwen3.5-0.8B}"
: "${REF_MODEL_PATH:?set REF_MODEL_PATH to its slime torch-dist conversion}"
: "${PROMPT_DATA:?set PROMPT_DATA to a small prepared TMAX JSONL}"
export TMAX_ROOT="${TMAX_ROOT:-${SLIME_DIR}/third_party/tmax}"
: "${TMAX_ROOT:?set TMAX_ROOT to the pinned TMAX checkout}"
: "${TMAX_TASK_DATA_DIR:?set TMAX_TASK_DATA_DIR to prepare_data/task_data}"

export TMAX_MAX_TURNS="${TMAX_MAX_TURNS:-8}"
export TMAX_ROLLOUT_TIMEOUT_SECONDS="${TMAX_ROLLOUT_TIMEOUT_SECONDS:-1200}"
export PYTHONUNBUFFERED=1

source "${SLIME_DIR}/scripts/models/qwen3.5-0.8B.sh"

ray stop --force >/dev/null 2>&1 || true
ray start --head --node-ip-address 127.0.0.1 --num-gpus 1 --disable-usage-stats

cd "${SLIME_DIR}"
python3 train.py \
  --actor-num-nodes 1 \
  --actor-num-gpus-per-node 1 \
  --rollout-num-gpus 1 \
  --num-gpus-per-node 1 \
  --colocate \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "${HF_CHECKPOINT}" \
  --ref-load "${REF_MODEL_PATH}" \
  --save "${SAVE_DIR:-/tmp/slime_tmax_qwen35_08b}" \
  --save-interval 9999 \
  --custom-generate-function-path examples.terminalbench2_rlvr.generate.generate \
  --custom-rollout-log-function-path examples.terminalbench2_rlvr.logging.add_tmax_metrics \
  --prompt-data "${PROMPT_DATA}" \
  --input-key prompt \
  --label-key label \
  --metadata-key metadata \
  --num-rollout 1 \
  --rollout-batch-size 1 \
  --n-samples-per-prompt 2 \
  --num-steps-per-rollout 1 \
  --global-batch-size 2 \
  --micro-batch-size 1 \
  --rollout-max-context-len 4096 \
  --rollout-max-response-len 3072 \
  --rollout-temperature 1.0 \
  --advantage-estimator grpo \
  --disable-grpo-std-normalization \
  --use-rollout-logprobs \
  --loss-type custom_loss \
  --custom-loss-function-path examples.terminalbench2_rlvr.loss.dppo_binary_tv_loss \
  --custom-config-path "${SCRIPT_DIR}/config.yaml" \
  --optimizer adam \
  --lr 1e-6 \
  --lr-decay-style constant \
  --weight-decay 0.1 \
  --adam-beta1 0.9 \
  --adam-beta2 0.98 \
  --optimizer-cpu-offload \
  --use-precision-aware-optimizer \
  --tensor-model-parallel-size 1 \
  --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 \
  --expert-model-parallel-size 1 \
  --expert-tensor-parallel-size 1 \
  --recompute-granularity full \
  --recompute-method uniform \
  --recompute-num-layers 1 \
  --use-dynamic-batch-size \
  --max-tokens-per-gpu 4096 \
  --rollout-num-gpus-per-engine 1 \
  --sglang-mem-fraction-static 0.25 \
  --sglang-tool-call-parser qwen3_coder \
  --sglang-reasoning-parser qwen3 \
  --attention-dropout 0.0 \
  --hidden-dropout 0.0 \
  --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 \
  --attention-backend flash \
  --use-wandb \
  --wandb-mode "${WANDB_MODE:-online}" \
  --wandb-project "${WANDB_PROJECT:-slime-terminalbench2-rlvr}" \
  --wandb-group "${WANDB_GROUP:-qwen35-08b-tmax-e2e-smoke}" \
  --log-multi-turn \
  --log-passrate
