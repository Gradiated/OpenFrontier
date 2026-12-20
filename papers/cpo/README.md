<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# Contrastive Preference Optimization

Haoran Xu et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2401.08417"><img src="../../docs/assets/cpo-arxiv.svg" alt="arXiv 2401.08417"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can one changed word teach a translator?

“The door is open” and “The door is closed” are both fluent. Only one translates the source correctly. CPO trains the preferred translation and directly penalizes the competing one.

The small English–French pairs illustrate the reference-free objective. Grad’s bundled graders do not implement the paper’s WMT evaluation. Supply a translation evaluation separately.

**Try this.** Replace the fluent mistranslations with nonsense. Check whether the model still catches subtle changes in meaning.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py cpo` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/cpo && cd cpo
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method and the budget. The [translation-pairs dataset](../../datasets/translation-pairs/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) before training. This objective also loads PyTorch.

For Cloud, run `grad login` once, then `grad run train.py`. For a local GPU use `grad local up -d`, `grad run train.py --local --plan`, then `grad run train.py --local`. The driver saves the plan and export references under `.grad/runs/`. Keep the terminal open.

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `grad run train.py --check`.
