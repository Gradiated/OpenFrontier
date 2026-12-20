<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Anchored Preference Optimization

Should both answers become less likely?

[![arXiv](https://img.shields.io/badge/arXiv-2408.06266-b31b1b)](https://arxiv.org/abs/2408.06266) · [Anchored Preference Optimization and Contrastive Revisions: Addressing Underspecification in Alignment](https://arxiv.org/abs/2408.06266)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Either answer can lose probability under a relative objective. APO-zero gives the preferred and rejected completions separate directions relative to their starting probabilities.

Use the zero anchor for pairs where the winner should improve. The experiment leaves contrastive revision generation out.

| Run | [Settings](experiments.py) |
| --- | --- |
| dpo | `enabled=False` |
| anchored | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/preferences/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py apo` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/apo && cd apo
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
