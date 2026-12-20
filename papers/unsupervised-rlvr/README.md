<sub>2026 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# How Far Can Unsupervised RLVR Scale?

What does the model learn by agreeing with itself?

[![arXiv](https://img.shields.io/badge/arXiv-2603.08660-b31b1b)](https://arxiv.org/abs/2603.08660) · [How Far Can Unsupervised RLVR Scale LLM Training?](https://arxiv.org/abs/2603.08660)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

A response earns credit for matching other completions. Unlike majority voting, a second-place cluster can receive partial credit.

This runs the intrinsic agreement ablation on training questions. Keep the true verifier for evaluation. A balanced two-way tie has zero signal.

| Run | [Settings](experiments.py) |
| --- | --- |
| centered | `enabled=False` |
| agreement | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/math-reasoning/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py unsupervised-rlvr` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/unsupervised-rlvr && cd unsupervised-rlvr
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
