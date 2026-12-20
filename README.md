<p align="center">
  <img src="docs/assets/openfrontier.svg" alt="OpenFrontier" width="100%">
</p>

<h3 align="center">Post-training papers you can run, inspect and change.</h3>

<p align="center">
  <a href="papers/INDEX.md"><img alt="250 paper examples" src="https://img.shields.io/badge/papers-250-e76c39"></a>
  <a href="datasets/"><img alt="18 datasets" src="https://img.shields.io/badge/datasets-18-397475"></a>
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

What would you change if you had the authors’ training loop open in your editor?

OpenFrontier collects **250 post-training experiments** in Python. Read the idea, find the line that implements it, then try your own version on a small model. Each example explains what it leaves out of the original study.

## Quickstart

Pick a method and run its training code with synthetic responses. You need [uv](https://docs.astral.sh/uv/) and Git. No account, GPU or model download required.

```sh
git clone -b feat/harbor-environments https://github.com/Gradiated/OpenFrontier.git
cd OpenFrontier
uv run verify.py lima                      # Learn from demonstrations
uv run verify.py dpo --experiment beta     # Change the strength of a preference
uv run verify.py dr-grpo --experiment ablation
```

Open [LIMA’s example selection](papers/lima/train.py), [DPO’s loss](papers/dpo/train.py) or [Dr. GRPO’s normalization](papers/dr-grpo/train.py). Change a line and run the same command. These checks exercise the method and its tests. Measuring whether your change helped takes a trained model and a held-out evaluation.

## Pick a question

| | Paper | Open the implementation |
| --- | --- | --- |
| Why do wrong answers get longer? | [Dr. GRPO](papers/dr-grpo/) | [Loss](papers/dr-grpo/train.py) · [Ablations](papers/dr-grpo/ablation.py) |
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

[Install the Grad CLI from source](#install-the-paper-cli) while the paper commands are in preview. From your clone, fork any [catalog entry](papers/INDEX.md) into a regular directory. Grad reads the committed files in the local repository.

```sh
grad papers fork dr-grpo --source "$PWD" --out ../dr-grpo
cd ../dr-grpo
grad train --plan
uv run --with-requirements requirements.txt python ablation.py --check
```

| What you want to change | Where to start |
| --- | --- |
| The loss or update rule | [train.py](papers/dpo/train.py) |
| The comparison | [ablation.py](papers/dr-grpo/ablation.py) |
| Training questions or preference pairs | [datasets/](datasets/) |
| Tools and rewards | [environments/](environments/) |
| The questions you hold out and how to score them | [benchmarks/](benchmarks/) |

The CLI plan reads files without executing Python. Review the fork before running its scripts. The [training guide](papers/README.md) covers custom data, local and cloud training, and comparing checkpoints. Real runs can incur charges.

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
cargo install --locked --git https://github.com/Gradiated/grad.git --rev 4392b6fa2dc4c8c47304b1e47aadccf5db576d1e grad-cli
export PATH="$HOME/.cargo/bin:$PATH"
grad papers list --source "$PWD"
```

The fork pins the matching Python SDK. Until it ships on PyPI, use that same version for sampler evaluations. From any fork with a completed run and its default benchmark imported, run the following after reviewing the evaluation plan and budget.

```sh
uv venv --python 3.12 .eval-venv
uv pip install --python .eval-venv/bin/python -r requirements.txt
GRAD_PYTHON="$PWD/.eval-venv/bin/python" grad eval --latest --limit 8 --plan
```

Replace `--plan` with `--wait` to evaluate. Use `uv run verify.py NAME` in the OpenFrontier clone to check uncommitted edits.

---

Maintained by [Gradiated](https://gradiated.com) and [contributors](https://github.com/Gradiated/OpenFrontier/graphs/contributors). Code is released under the [MIT license](LICENSE). Papers, datasets and models retain their own licenses.
