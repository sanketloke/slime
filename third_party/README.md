# Source dependencies

`tmax/` is a Git submodule pinned to revision `7387d2f9142397a458dc39f0827a2ab0b4c03cda`. The terminal-RL adapter validates both that commit and a SHA256 over the environment implementation before launching a task.

SGLang and Megatron-LM are already pinned and installed by slime's `build_conda.sh`; they are not duplicated as submodules. Their expected revisions, together with the slime, TMAX, dataset, and model revisions, are recorded in `UPSTREAM_REVISIONS.json` at the repository root.

Clone this branch with `--recurse-submodules`, or initialize an existing checkout with:

```bash
git submodule update --init --recursive
```
