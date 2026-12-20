<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Test-Time Reinforcement Learning

Can votes replace an answer key?

[![arXiv](https://img.shields.io/badge/arXiv-2504.16084-b31b1b)](https://arxiv.org/abs/2504.16084) · [TTRL: Test-Time Reinforcement Learning](https://arxiv.org/abs/2504.16084)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Treat the most frequent final answer as the target and reward agreement. A wrong majority reinforces itself, so keep the real verifier available for evaluation.

This is the voting update on training problems. It uses deterministic first-seen tie breaking and no adaptation to the held-out benchmark.

| Run | [Settings](experiments.py) |
| --- | --- |
| centered | `enabled=False` |
| vote | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/math-reasoning/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py ttrl` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/ttrl && cd ttrl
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
