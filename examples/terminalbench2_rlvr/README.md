# Terminal-agent RL on TMAX

The complete environment and training design is in [`TERMINAL_BENCH_2_TASK.md`](../../TERMINAL_BENCH_2_TASK.md).

This example runs TMAX terminal tasks through slime without reimplementing either framework. slime owns SGLang generation, exact rollout log-probabilities, trajectory assembly, centered group advantages, Megatron updates, weight synchronization, and W&B. The pinned TMAX `SWERLVanilluxSandboxEnv` owns fresh containers, persistent Bash state, protected test upload, and the verifier reward.

The example adds only the glue between those systems:

- `dataset.py` pins `allenai/tmax-15k-open-instruct`, validates its schema, writes slime JSONL, and extracts task fixtures separately from prompts.
- `tmax_env.py` validates the TMAX source revision and maps one slime sample to one fresh Vanillux episode.
- `generate.py` implements the multi-turn SGLang → Bash → observation → submit loop. It records exact sampled IDs/log-probabilities through slime's `TrajectoryManager`; environment tokens are loss-masked.
- `loss.py` implements the DPPO Binary-TV mask using slime's custom loss signature.
- `logging.py` adds invalid-call, sandbox-step, submission, truncation-cause, and infrastructure-abort metrics without replacing slime's standard W&B metrics.
- `observations/tmax_random_sample.md` contains eight reproducibly sampled task instructions, setup scripts, and hidden verifiers for manual inspection only.
- `run_qwen35_9b.sh` configures a distributed Qwen3.5-9B run; `run_qwen35_08b_1x3090.sh` is a one-GPU systems smoke.
- `tests/` exercises the complete loop with deterministic fake SGLang and environment boundaries, then imports the real pinned TMAX classes and checks independent parquet/task-data prompt agreement.

## Prepare data

The revision is a source constant, not a command-line `latest` value:

```bash
cd slime
python -m examples.terminalbench2_rlvr.dataset \
  --output-dir /data/tmax-15k-pinned
```

This produces:

```text
/data/tmax-15k-pinned/
├── manifest.json       # revision, realized row count, JSONL SHA256
├── candidates.jsonl    # all public candidates; admission/splitting is a separate gate
└── task_data/          # setup/instruction/hidden tests; never put in prompts
```

Do not pass `--apply-chat-template` to slime. `generate.py` must render the unmodified message list together with the Bash schema on every turn so token provenance remains attached to the exact SGLang request.

## Environment

Install slime with its standard pinned CUDA/SGLang/Megatron setup, then install the small TMAX environment extras:

```bash
pip install -r examples/terminalbench2_rlvr/requirements-env.txt
export TMAX_ROOT="$PWD/third_party/tmax"
export TMAX_TASK_DATA_DIR=/data/tmax-15k-pinned/task_data
```

The Docker daemon must be reachable from every rollout worker. TMAX image names come from each pinned dataset row; credentials for that registry are deployment inputs and are not stored here.

## Validate

```bash
TMAX_ROOT="$PWD/third_party/tmax" \
TMAX_SNAPSHOT_DIR=/path/to/hf-snapshot/7b090eca98bf351356bc1c64290c5c4a09f2f98c \
PYTHONPATH=. pytest -q examples/terminalbench2_rlvr/tests
```

The important integration assertion is:

```text
tokens:                initial prompt | sampled turn | observation | sampled turn
loss_mask:                              1              0             1
rollout_log_probs:                      SGLang         0             SGLang
reward:                 final TMAX StepResult.reward
```

Missing log-probabilities, prompt/task-data drift, a wrong TMAX revision, reset failure, or grader failure aborts and removes the optimizer sample. A valid trajectory that simply fails to submit is retained with reward zero.

## Run

For the distributed Qwen3.5-9B run, start a Ray cluster with separate training and rollout GPU pools, then set the checkpoint and data paths:

```bash
export HF_CHECKPOINT=/models/Qwen3.5-9B
export REF_MODEL_PATH=/models/Qwen3.5-9B_torch_dist
export PROMPT_DATA=/data/tmax-15k-pinned/admitted_train.jsonl
export TMAX_ROOT="$PWD/third_party/tmax"
export TMAX_TASK_DATA_DIR=/data/tmax-15k-pinned/task_data
export WANDB_API_KEY=...  # environment or `wandb login`; never commit it
bash examples/terminalbench2_rlvr/run_qwen35_9b.sh
```

The RTX 3090 script uses Qwen3.5-0.8B, two rollouts, short context, CPU optimizer offload, and colocated SGLang. It is intended only to prove that the actual free-form terminal loop reaches the trainer:

```bash
bash examples/terminalbench2_rlvr/run_qwen35_08b_1x3090.sh
```
