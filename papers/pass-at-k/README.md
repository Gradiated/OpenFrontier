<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Pass@k Training

If two answers are already correct, how much is a third worth?

[![arXiv](https://img.shields.io/badge/arXiv-2508.10751-b31b1b)](https://arxiv.org/abs/2508.10751) · [Pass@k Training for Adaptively Balancing Exploration and Exploitation of Large Reasoning Models](https://arxiv.org/abs/2508.10751)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Ask whether one more success changes the chance of finding at least one correct solution in two draws. The effect depends on how many other attempts failed.

Use the exact leave-one-out probability of drawing a failure for the second slot, with sampling without replacement inside each group.

| Run | [Settings](experiments.py) |
| --- | --- |
| centered | `enabled=False` |
| pass-two | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/math-reasoning/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py pass-at-k` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/pass-at-k && cd pass-at-k
grad run train.py --plan
grad run train.py --check
grad run train.py
```

Use [gsm8k](../../benchmarks/gsm8k/) as a separate transfer check. Import it once per workspace and inspect the evaluation budget before running.

```sh
grad datasets import benchmark gsm8k
grad run benchmarks/gsm8k/benchmark.py --latest --limit 8 --plan
grad run benchmarks/gsm8k/benchmark.py --latest --limit 8 --wait
```
