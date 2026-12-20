<sub>2026 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Posterior Label Correction

Should an ambiguous pair count as a tie?

[![arXiv](https://img.shields.io/badge/arXiv-2608.30597-b31b1b)](https://arxiv.org/abs/2608.30597) · [PLC-DPO: Posterior Label Correction in Noisy and Ambiguous Preference Optimization](https://arxiv.org/abs/2608.30597)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

A confident model disagreement suggests a possible label flip. A small gap can suggest a tie. Give each interpretation its own weight.

The three-way router here uses fixed prior weights and detached margins. It isolates routing without the paper’s fitted calibration.

| Run | [Settings](experiments.py) |
| --- | --- |
| dpo | `enabled=False` |
| route | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py plc-dpo` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/plc-dpo && cd plc-dpo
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
