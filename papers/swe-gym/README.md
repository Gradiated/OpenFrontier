<sub>2024 &nbsp; / &nbsp; AGENT TRAINING</sub>

# SWE-Gym

A patch can look reasonable and still leave a customer’s bug untouched. Should the model study that attempt?

[![arXiv](https://img.shields.io/badge/arXiv-2412.21139-b31b1b)](https://arxiv.org/abs/2412.21139) · [Authors’ code](https://github.com/SWE-Gym/SWE-Gym)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Let the test decide

The training repository counts returned items as purchases. Two agents inspect the same function. One fixes the sum and the other leaves the behavior unchanged. The [test](https://github.com/Gradiated/OpenFrontier/blob/main/environments/repo-repair/tests/check.py) distinguishes the two.

The `successful` run imitates only the passing trajectory. `all-traces` also imitates the failed attempt. Both train on assistant actions, with command output available as context. The ablation adds a run that trains just the final action. Filtering changes how many training tokens the model sees, even with the same number of optimizer steps.

The [repair suite](../../benchmarks/repair-suite/) holds out a median calculation and a bug spanning PostgreSQL and ClickHouse. This small experiment covers supervised policy training. It omits the paper’s learned verifier and best-of-N selection.

## Quickstart

Run `uv run verify.py swe-gym` in an OpenFrontier clone to check both the default comparison and the ablations with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review [train.py](train.py) and [experiments.py](experiments.py) before running them. To try the version in a local OpenFrontier clone, run the fork command at its root with `--source .`.

```sh
grad fork openfrontier/swe-gym && cd swe-gym
grad run train.py --plan
grad run train.py --check
grad run train.py
```

The last command starts paid training. Review the task files before running. The agent uses local Docker and a Grad sampler. Task instructions and evaluation outputs go to your workspace.

```sh
grad run benchmarks/repair-suite/benchmark.py --latest --limit 2 --plan
grad run benchmarks/repair-suite/benchmark.py --latest --limit 2 --wait
```

[Training data](../../datasets/repo-repair-traces/) · [repair-suite](../../benchmarks/repair-suite/)

## Move beyond the starter repository

Run `uv run prepare_traces.py --limit 4` inside the fork to get [the released OpenHands conversations](https://huggingface.co/datasets/SWE-Gym/OpenHands-SFT-Trajectories). Review the file, then use it in place of `datasets/repo-repair-traces/train.jsonl`. These examples all passed. Choose `grad run imitation.py --plan` to compare all assistant turns with the final turn. Check the context limit first. The original OpenHands tool syntax differs from Grad’s bash interface. Use a matching agent harness for a faithful comparison.

For [SWE-bench Verified](../../benchmarks/swe-bench-verified/), run `uv run benchmarks/swe-bench-verified/prepare.py` and review the tasks. Use `grad run benchmarks/swe-bench-verified/benchmark.py --latest --limit 1 --plan` to inspect one attempt per model. The default agent has bash and a short turn limit. Record that distinction when reporting results.
