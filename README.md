<p align="center">
  <img src="docs/assets/openfrontier.svg" alt="OpenFrontier" width="100%">
</p>

<h3 align="center">Post-training papers you can run, inspect and change.</h3>

<p align="center">
  <a href="papers/INDEX.md"><img alt="250 paper examples" src="https://img.shields.io/badge/papers-250-e76c39"></a>
  <a href="datasets/"><img alt="15 datasets" src="https://img.shields.io/badge/datasets-15-397475"></a>
  <a href="environments/"><img alt="17 environments" src="https://img.shields.io/badge/environments-17-397475"></a>
  <a href="benchmarks/"><img alt="19 benchmarks" src="https://img.shields.io/badge/benchmarks-19-417495"></a>
  <a href="https://github.com/Gradiated/OpenFrontier/actions/workflows/check.yml"><img alt="Paper checks" src="https://github.com/Gradiated/OpenFrontier/actions/workflows/check.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-263842"></a>
</p>

<p align="center">
  <a href="#quickstart"><b>Quickstart</b></a> ·
  <a href="papers/INDEX.md"><b>Browse papers</b></a> ·
  <a href="#fork-a-paper"><b>Fork a paper</b></a> ·
  <a href="papers/README.md"><b>Training guide</b></a> ·
  <a href="CONTRIBUTING.md"><b>Contribute</b></a>
</p>

**Why do wrong answers get longer during training?** Imagine two equally wrong answers. One takes 100 tokens, the other takes 400. If you divide the penalty by the length of each answer, every token in the longer mistake gets a quarter of the penalty.

That one line of code is half the story behind [Dr. GRPO](papers/dr-grpo/). The other half is how you score an answer relative to its peers.

```diff
- advantage = (reward - group_mean) / group_std
+ advantage = reward - group_mean

- token_weight = advantage / response_length
+ token_weight = advantage / max_tokens
```

Which change matters more? [Run all four combinations](papers/dr-grpo/experiments.py), keep the model and questions fixed, and measure how long the mistakes get.

OpenFrontier is a collection of small-model experiments built around questions like this. Each folder pairs a paper with readable Python, a training setup and something worth changing.

## Quickstart

With [uv](https://docs.astral.sh/uv/) installed, try the four-way comparison on your laptop. No GPU, account or model download required.

```sh
git clone https://github.com/Gradiated/OpenFrontier.git
cd OpenFrontier
uv run verify.py dr-grpo --experiment ablation
```

This runs the [loss tests](papers/dr-grpo/test_objective.py) and exercises the training loop with synthetic responses. It checks the math and the wiring. To measure what a model learns, [train it](#fork-a-paper).

Try changing the length divisor in [train.py](papers/dr-grpo/train.py) and run the check again. Which test catches it?

## Pick a question

| | Paper | Open the implementation |
| --- | --- | --- |
| Why do wrong answers get longer? | [Dr. GRPO](papers/dr-grpo/) | [Loss](papers/dr-grpo/train.py) · [Ablations](papers/dr-grpo/experiments.py) |
| When should you give a model more room to think? | [DeepScaleR](papers/deepscaler/) | [Rollout schedules](papers/deepscaler/train.py) · [AIME](benchmarks/aime24/) |
| Should a lucky answer count more on a hard problem? | [REINFORCE++](papers/reinforce-plus-plus/) | [Reward normalization](papers/reinforce-plus-plus/train.py) |
| Does explaining a search help with the next lookup? | [ReAct](papers/react/) | [Demonstrations](datasets/evidence-search-traces/train.jsonl) · [HotpotQA](benchmarks/hotpotqa/) |
| What can a coding agent learn from a failed patch? | [SWE-Gym](papers/swe-gym/) | [Trace selection](papers/swe-gym/train.py) · [Repair tasks](benchmarks/repair-suite/) |
| What if every answer gets the same reward? | [DAPO](papers/dapo/) | [Sampler and clipping](papers/dapo/train.py) |
| How strongly should one preference change a model? | [DPO](papers/dpo/) | [Objective](papers/dpo/train.py) · [β sweep](papers/dpo/experiments.py) |
| Can a model learn from a problem it got wrong? | [STaR](papers/star/) | [Retry with a hint](papers/star/train.py) |
| Who should write the training answers? | [GKD](papers/gkd/) | [Student rollouts](papers/gkd/train.py) |
| Can a correct answer teach a model what to search for? | [Search-R1](papers/search-r1/) | [Training loop](papers/search-r1/train.py) · [Search environment](environments/search/) |
| When is it worth calling a calculator? | [ReTool](papers/retool/) | [Training loop](papers/retool/train.py) · [Tool](environments/arithmetic-tool/) |

**[Browse all 250 examples by topic →](papers/INDEX.md)**

## Fork a paper

A paper fork is a directory you own. [Grad](https://github.com/Gradiated/grad) pulls the training code, tasks, scoring logic and benchmark settings together at one Git revision. Open the files in your editor, import a function in a notebook or hand the folder to a coding agent.

> The [paper commands](https://github.com/Gradiated/grad/pull/274) and [SDK login](https://github.com/Gradiated/grad/pull/279) are in preview. Use the [source install](#install-the-paper-cli) below. The quickstart above works independently.

```sh
grad papers fork dr-grpo
cd dr-grpo
grad train --experiment ablation --plan
```

The plan shows the model, runs and total training budget. Review the code before training. For Cloud, run `grad login` once, then `grad train --experiment ablation`. If login is unavailable, set `GRADIATED_API_KEY`. You can also follow the [local GPU instructions](papers/README.md#train-and-compare). Cloud training and evaluation can incur charges.

| To change… | Edit |
| --- | --- |
| How a model learns | [train.py](papers/dr-grpo/train.py) |
| Which variants to compare | [experiments.py](papers/dr-grpo/experiments.py) |
| The model, data source or budget | [paper.toml](papers/dr-grpo/paper.toml) |
| Examples, preferences and recorded tool use | [datasets/](datasets/) |
| What counts as a correct answer | [environments/](environments/) |
| How to measure the result | [benchmarks/](benchmarks/) |

The [training guide](papers/README.md) shows how to combine one paper’s loss with another’s sampler, bring your own data and evaluate checkpoints side by side.

## Run an environment with Harbor

Each [environment](environments/) is a standalone [Harbor task](https://docs.harborframework.com/tasks/overview). Try the math task’s reference solution with Docker.

```sh
uvx --from harbor==0.30.0 harbor run -p environments/math-reasoning -a oracle
```

The portable check scores a batch of answers. During training, the included Python adapters handle individual examples and tool calls without starting a container per rollout. [How the two paths work →](environments/README.md#training-and-evaluation)

## What has been reproduced?

**These are implementations and experiments.** A passing check means the code ran on synthetic examples. It tells you nothing about benchmark accuracy.

The [citation index](papers/CITATIONS.md) explains how we selected 100 papers and identifies 45 reduced studies. For instance, [InstructGPT](papers/instructgpt/) focuses on ranking preferences, and [Search-R1](papers/search-r1/) searches four local documents. Another 150 studies were selected by topic, including methods for coding, reasoning and preference learning. Find them in the [full catalog](papers/INDEX.md).

When you test a claim, share the exact code revision, model, data, seeds, baseline and evaluation settings. A well-documented result that disagrees with a paper is especially useful. [Contributions are welcome.](CONTRIBUTING.md)

## Install the paper CLI

With [Rust](https://rustup.rs/) and Git installed, build the revision that reads this repository.

```sh
cargo install --locked --git https://github.com/Gradiated/grad.git --rev f43ea5a46b41b403cb21693f23ff04074216b0aa grad-cli
export PATH="$HOME/.cargo/bin:$PATH"
grad papers list
```

The fork pins the matching Python SDK. Until it ships on PyPI, use that same version for sampler evaluations. From a Dr. GRPO fork with a completed run and MATH500 imported, run the following after reviewing the evaluation plan and budget.

```sh
uv venv --python 3.12 .eval-venv
uv pip install --python .eval-venv/bin/python -r requirements.txt
GRAD_PYTHON="$PWD/.eval-venv/bin/python" grad eval --latest --benchmark math500 --limit 8 --wait
```

To fork from your own committed changes, run `grad papers fork dr-grpo --source "$PWD"` at the root of your OpenFrontier clone. Use `uv run verify.py dr-grpo` to check uncommitted edits.

---

Maintained by [Gradiated](https://gradiated.com) and [contributors](https://github.com/Gradiated/OpenFrontier/graphs/contributors). Code is released under the [MIT license](LICENSE). Papers, datasets and models retain their own licenses.
