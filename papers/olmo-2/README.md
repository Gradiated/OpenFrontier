<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# OLMo 2

What does preference tuning add after instruction tuning?

[![arXiv](https://img.shields.io/badge/arXiv-2501.00656-b31b1b)](https://arxiv.org/abs/2501.00656) · [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Start both runs with the same supervised updates. Spend the remaining steps either imitating accepted answers or contrasting them with rejected ones.

This isolates the transition from SFT to preference training. DPO uses the original base as reference. The final reinforcement phase is omitted.

| Run | [Settings](experiments.py) |
| --- | --- |
| sft | `enabled=False` |
| then-dpo | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py olmo-2` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/olmo-2 && cd olmo-2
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
