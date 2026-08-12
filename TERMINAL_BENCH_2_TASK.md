# Terminal-Bench 2 RLVR with TMAX and slime

## Overview

This design trains a terminal agent with verifiable rewards by connecting slime's SGLang-to-Megatron RL pipeline to the TMAX sandbox and verifier environment.

| Component | Configuration |
|---|---|
| RL framework | slime, revision `681b3adca54105d5ecd3fb822fa0dc58a427e0f9` |
| Environment | TMAX `SWERLVanilluxSandboxEnv`, revision `7387d2f9142397a458dc39f0827a2ab0b4c03cda` |
| Evaluation benchmark | Terminal-Bench 2.0 |
| Base model | `Qwen/Qwen3.5-9B`, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Algorithm | Synchronous DPPO with Binary-TV and centered group advantages |
| Training source | Pinned `allenai/tmax-15k-open-instruct` snapshot |
| Primary metric | Terminal-Bench 2.0 pass@1 |

The integration remains an example inside slime. slime owns rollout scheduling, SGLang generation, exact rollout log-probabilities, trajectory assembly, advantage computation, Megatron updates, weight synchronization, and standard W&B metrics. TMAX owns sandbox reset, persistent Bash state, protected test upload, and verifier execution.

Exact source, dataset, model, and environment revisions are recorded in [`UPSTREAM_REVISIONS.json`](UPSTREAM_REVISIONS.json). TMAX is included as a pinned Git submodule under [`third_party/tmax`](third_party/tmax). Model weights, container images, dataset artifacts, and credentials remain external runtime inputs.

## Implementation

The adapter is contained in [`examples/terminalbench2_rlvr`](examples/terminalbench2_rlvr):

| File | Responsibility |
|---|---|
| [`dataset.py`](examples/terminalbench2_rlvr/dataset.py) | Validate the pinned TMAX dataset, write slime JSONL, and extract task fixtures separately from prompts |
| [`tmax_env.py`](examples/terminalbench2_rlvr/tmax_env.py) | Validate the TMAX checkout and map each slime sample to a fresh sandbox episode |
| [`generate.py`](examples/terminalbench2_rlvr/generate.py) | Run the multi-turn SGLang → Bash → observation → submit loop and record exact-token trajectories |
| [`loss.py`](examples/terminalbench2_rlvr/loss.py) | Apply the DPPO Binary-TV mask through slime's custom loss hook |
| [`logging.py`](examples/terminalbench2_rlvr/logging.py) | Add sandbox, submission, truncation, and infrastructure metrics |
| [`run_qwen35_9b.sh`](examples/terminalbench2_rlvr/run_qwen35_9b.sh) | Configure a distributed Qwen3.5-9B run |
| [`run_qwen35_08b_1x3090.sh`](examples/terminalbench2_rlvr/run_qwen35_08b_1x3090.sh) | Configure a one-GPU integration smoke test |
| [`tests/`](examples/terminalbench2_rlvr/tests) | Check dataset contracts, rollout provenance, failure semantics, loss equivalence, logging, and launch wiring |

## Environment contract

Each dataset row contains the original system and user messages plus only the routing fields required to launch the environment: task ID, image, source, environment name, dataset ID, and dataset revision. Setup scripts and hidden tests remain in the task-data tree and never enter the model prompt.

At turn `t`, the policy observes the task, the Bash tool schema, prior assistant actions, and prior terminal output:

```math
s_t = \left(I, a_1, o_1, \ldots, a_{t-1}, o_{t-1}\right).
```

The policy emits an autoregressive token sequence. The environment accepts a response only when it parses to exactly one `bash(command=...)` tool call. Commands execute in a persistent sandbox. The distinguished command `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` ends the episode and requests grading.

The rollout hook sends rendered token IDs to SGLang and records the returned sampled IDs and per-token behavior log-probabilities. Decoded text is used only for tool-call parsing; it is never re-tokenized to reconstruct training targets.

Trajectory tensors preserve token provenance:

```text
tokens:                initial prompt | sampled turn | observation | sampled turn
loss_mask:                              1              0             1
rollout_log_probs:                      SGLang         0             SGLang
reward:                 final TMAX StepResult.reward
```

Missing log-probabilities, task-data drift, an unexpected source revision, reset failure, or grader failure aborts the sample. A valid trajectory that reaches a normal terminal condition without passing the verifier remains a zero-reward sample.

## Data preparation

Materialize the pinned dataset and task fixtures with:

```bash
python -m examples.terminalbench2_rlvr.dataset \
  --output-dir /data/tmax-15k-pinned
```

The output separates public prompt records from protected environment data:

```text
/data/tmax-15k-pinned/
├── manifest.json
├── candidates.jsonl
└── task_data/
```

Admission and train/dev splitting are separate, deterministic steps. Splits should be grouped by task family or normalized task signature to prevent near-duplicate leakage. Terminal-Bench 2.0 remains evaluation-only.

## Reward and optimization

TMAX returns a binary verifier reward for each completed episode. For a rollout group `g`, slime computes a centered group advantage:

```math
A_i = R_i - \bar{R}_{g(i)}.
```

For sampled token `t`, the policy ratio and Binary-TV distance are:

```math
\rho_{i,t} = \exp\!\left(\log \pi_\theta(a_{i,t}\mid s_{i,t})
- \log \mu(a_{i,t}\mid s_{i,t})\right),
```

```math
d_{i,t} = \left|\mu(a_{i,t}\mid s_{i,t})
- \pi_\theta(a_{i,t}\mid s_{i,t})\right|.
```

The Binary-TV mask blocks a token only when it is already outside the trust region and its update would move the ratio farther from one. Observation tokens are excluded by the loss mask.

The distributed launcher uses the following baseline configuration:

| Parameter | Value |
|---|---:|
| Optimizer | Adam, `betas=(0.9, 0.98)`, weight decay `0.1` |
| Learning rate | `1e-6`, constant schedule |
| Rollouts | 8 tasks × 32 trajectories per optimizer step |
| Sampling temperature | `1.0` |
| Context | 67,584 total tokens; 65,536 response budget |
| Tool budget | 64 Bash calls; 120 seconds per command |
| Loss | DPPO Binary-TV, `delta=0.10`; no reference KL |
| Precision | BF16 model with FP32 gradient accumulation, attention softmax, and log-probability reduction |
| Topology | 16 trainer GPUs and 48 single-GPU rollout engines |

Before scaling, a fixed-token probe should compare SGLang and Megatron sampled-token log-probabilities across single and batched inference. Policy ratios, Binary-TV keep rate, gradient norm, entropy, invalid calls, truncations, environment failures, and train/rollout log-probability error should remain visible during training.

## Validation

Install the TMAX environment dependencies and initialize the submodule:

```bash
git submodule update --init --recursive
pip install -r examples/terminalbench2_rlvr/requirements-env.txt
```

Run the integration tests with the pinned TMAX checkout and dataset snapshot:

```bash
TMAX_ROOT="$PWD/third_party/tmax" \
TMAX_SNAPSHOT_DIR=/path/to/hf-snapshot/7b090eca98bf351356bc1c64290c5c4a09f2f98c \
PYTHONPATH=. pytest -q examples/terminalbench2_rlvr/tests
```

The one-GPU launcher validates the free-form rollout and trainer wiring with Qwen3.5-0.8B, short context, CPU optimizer offload, and colocated rollout/training:

```bash
bash examples/terminalbench2_rlvr/run_qwen35_08b_1x3090.sh
```

For the distributed configuration, provide the model and data paths, ensure the Ray cluster exposes separate training and rollout GPU pools, and run:

```bash
export HF_CHECKPOINT=/models/Qwen3.5-9B
export REF_MODEL_PATH=/models/Qwen3.5-9B_torch_dist
export PROMPT_DATA=/data/tmax-15k-pinned/admitted_train.jsonl
export TMAX_ROOT="$PWD/third_party/tmax"
export TMAX_TASK_DATA_DIR=/data/tmax-15k-pinned/task_data
bash examples/terminalbench2_rlvr/run_qwen35_9b.sh
```

W&B credentials and project overrides are supplied through the environment and are never stored in the repository.

## Evaluation

Select checkpoints on a fixed development manifest using mean pass@1 and prespecified sampling seeds. Evaluate the selected checkpoint and base model on Terminal-Bench 2.0 with the same harness revision, sandbox backend, action budget, token budget, and seeds. Report mean pass@1 with paired confidence intervals over tasks.

Terminal-Bench tasks and verifier content must not enter training, prompt tuning, verifier repair, or checkpoint selection.

## References

1. [slime](https://github.com/THUDM/slime/tree/681b3adca54105d5ecd3fb822fa0dc58a427e0f9)
2. [slime customization guide](https://github.com/THUDM/slime/blob/681b3adca54105d5ecd3fb822fa0dc58a427e0f9/docs/en/get_started/customization.md)
3. Merrill et al., [Terminal-Bench](https://arxiv.org/abs/2601.11868)
4. Ivison et al., [TMAX: A Simple Recipe for Terminal Agents](https://arxiv.org/abs/2606.23321)
5. [Pinned TMAX-15K dataset](https://huggingface.co/datasets/allenai/tmax-15k-open-instruct/tree/7b090eca98bf351356bc1c64290c5c4a09f2f98c)
6. [Pinned TMAX source](https://github.com/hamishivi/tmax/tree/7387d2f9142397a458dc39f0827a2ab0b4c03cda)
7. Qi et al., [Rethinking the Trust Region in LLM Reinforcement Learning](https://arxiv.org/abs/2602.04879)
