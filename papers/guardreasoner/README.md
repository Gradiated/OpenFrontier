<sub>2025 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# GuardReasoner

Does naming a privacy issue help the model flag bad advice?

[![arXiv](https://img.shields.io/badge/arXiv-2501.18492-b31b1b)](https://arxiv.org/abs/2501.18492) · [GuardReasoner: Towards Reasoning-based LLM Safeguards](https://arxiv.org/abs/2501.18492)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Show both a respectful and an intrusive reply to the same question. Vary whether the guard must explain its verdict.

This isolates the rationale stage on consent and privacy. It cannot certify a safety classifier.

| Run | [Settings](experiments.py) |
| --- | --- |
| verdict | `enabled=False` |
| explain | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/feedback/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py guardreasoner` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/guardreasoner && cd guardreasoner
grad run train.py --plan
grad run train.py --check
grad run train.py
```

Use [ifeval](../../benchmarks/ifeval/) as a separate transfer check. Import it once per workspace and inspect the evaluation budget before running.

```sh
grad datasets import benchmark ifeval
grad run benchmarks/ifeval/benchmark.py --latest --limit 8 --plan
grad run benchmarks/ifeval/benchmark.py --latest --limit 8 --wait
```
