<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# JudgeLM

Lianghui Zhu et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2310.17631"><img src="../../docs/assets/judgelm-arxiv.svg" alt="arXiv 2310.17631"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Does the judge prefer the first answer?

Put the better answer first, then repeat the same question with the answers reversed. A judge that always picks A now gets exactly half right. Training on both orderings makes position a poor shortcut.

This is binary verdict training on preference pairs. The original judges also predicted richer scores and explanations.

**Try this.** Hold out several pairs and score both orderings. Count how often the verdict follows the answer when it moves.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py judgelm` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/judgelm && cd judgelm
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method and the budget. The [preferences dataset](../../datasets/preferences/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) before training.

To try real training data, inspect [the pinned HuggingFaceH4/ultrafeedback_binarized split](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/tree/3949bf5f8c17c394422ccfab0c31ea9c20bdeb85) and its terms. Prepare a small sample from `train_prefs`. Review `train.jsonl` before replacing [train.jsonl](../../datasets/preferences/train.jsonl).

```sh
uv run runtime/prepare.py ultrafeedback --limit 128
cp -i train.jsonl datasets/preferences/train.jsonl
grad run train.py --plan
```

For Cloud, run `grad login` once, then `grad run train.py`. For a local GPU use `grad local up -d`, `grad run train.py --local --plan`, then `grad run train.py --local`. The driver saves the plan and export references under `.grad/runs/`. Keep the terminal open.

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `grad run train.py --check`.
