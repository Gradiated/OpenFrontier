<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# ThinkPrune

Can a trained reasoner learn to finish with less space?

[![arXiv](https://img.shields.io/badge/arXiv-2504.01296-b31b1b)](https://arxiv.org/abs/2504.01296) · [ThinkPrune: Pruning Long Chain-of-Thought of LLMs via Reinforcement Learning](https://arxiv.org/abs/2504.01296)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Start with the full generation budget, then progressively lower the ceiling. Changing the cap during learning gives the policy a chance to adapt.

The shortened schedule shrinks to half the starting budget over four batches. Check truncations before attributing changes to concision.

| Run | [Settings](experiments.py) |
| --- | --- |
| fixed | `enabled=False` |
| prune | `enabled=True` |

Read the [training code](train.py) alongside the [starter environment](../../environments/math-reasoning/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py thinkprune` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/thinkprune && cd thinkprune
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
