<p align="center">
  <img src="docs/assets/openfrontier.svg" alt="OpenFrontier" width="100%">
</p>

<h3 align="center">Fork a post-training paper and run it on a small model.</h3>

<p align="center">
  <a href="papers/INDEX.md"><img alt="250 paper examples" src="https://img.shields.io/badge/papers-250-e76c39"></a>
  <a href="datasets/"><img alt="18 datasets" src="https://img.shields.io/badge/datasets-18-397475"></a>
  <a href="environments/"><img alt="17 environments" src="https://img.shields.io/badge/environments-17-397475"></a>
  <a href="benchmarks/"><img alt="19 benchmarks" src="https://img.shields.io/badge/benchmarks-19-417495"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-263842"></a>
</p>

<p align="center">
  <a href="#quickstart"><b>Quickstart</b></a> ·
  <a href="#papers"><b>Papers</b></a> ·
  <a href="papers/INDEX.md"><b>All 250 papers</b></a> ·
  <a href="papers/README.md"><b>Training guide</b></a> ·
  <a href="#contributing"><b>Contributing</b></a>
</p>

OpenFrontier brings **250 post-training papers** into your editor. Fork one with [Grad](https://github.com/Gradiated/grad) and you get a Python project with the training loop, starter data and evaluation code. Change the loss, swap in your own examples or run the authors’ idea on a smaller model.

## Quickstart

<a name="install-the-paper-cli"></a>

### 1. Fork a paper

Start with [Dr. GRPO](papers/dr-grpo/). Imagine a model makes the same mistake in 50 tokens and in 200. GRPO divides the penalty by the length of the answer, so each token in the longer mistake gets a quarter of the penalty. Dr. GRPO uses a fixed divisor. You’ll compare the two on the same math problems.

You’ll need Git, [uv](https://docs.astral.sh/uv/) and [Grad](https://github.com/Gradiated/grad#quickstart) 0.8 or newer. Grad uses uv to install the fork’s Python dependencies.

```bash
grad fork openfrontier/dr-grpo
cd dr-grpo
```

<details>
<summary>Need Grad, or getting “unrecognized subcommand 'fork'”?</summary>

Check `grad --version`. If Homebrew offers 0.8 or newer, run `brew install gradiated/tap/grad` or `brew upgrade gradiated/tap/grad`. Otherwise, build the matching CLI with [Rust](https://rustup.rs/).

```bash
cargo install --locked --git https://github.com/Gradiated/grad.git --rev 4501c582758c9786bbb811dd61371dc082a50b5c grad-cli
```

Make sure `grad --version` picks up the new binary, then repeat the fork command.

</details>

### 2. Try the comparison for free

Open [train.py](papers/dr-grpo/train.py) and find `objective()`. The two switches control how the model compares answers and how much weight each token gets. Run the tests and take one training step with synthetic responses.

```bash
grad run train.py --check
```

Look for `"checked": ["grpo", "dr-grpo"]` and `"synthetic": true`. This checks the training loop locally. You don’t need a login, a GPU or a model download.

### 3. Change the experiment

At the bottom of `train.py`, double the number of answers the model tries per question.

```diff
-        group_size=4,
+        group_size=8,
```

```bash
grad run train.py --check
grad run ablation.py --check
```

Both commands should now print `"group_size": 8`. [ablation.py](papers/dr-grpo/ablation.py) tries all four combinations of the two switches, so you can isolate the effect of each change. To try your own questions, edit [datasets/math-reasoning/train.jsonl](datasets/math-reasoning/train.jsonl) and rerun the check.

### 4. Train both models

Preview the comparison first. The plan runs local Python and prints the model, settings and spending cap without starting a model.

```bash
grad run train.py --plan
```

The next step starts **paid training on Grad Cloud**. Both runs start from Qwen3.5-2B and use the same 16 questions. The default $2 cap is split evenly between them. Keep the terminal open while they train.

```bash
grad login
grad run train.py
```

Prefer to use your own GPU? Follow the [local training guide](papers/README.md).

### 5. Compare the checkpoints

Import [MATH500](benchmarks/math500/) once per workspace. Use `--latest` to test both checkpoints from the last completed comparison on the same eight held-out questions. Evaluation has its own spending cap.

```bash
grad datasets import benchmark math500
grad run benchmarks/math500/benchmark.py --latest --limit 8 --wait
```

Compare the scores alongside `incorrect_tokens` in the training logs. Did mistakes get shorter? Did accuracy change? Eight questions are enough to check the workflow. Remove `--limit 8` to score all 500.

## Papers

These are some of the most cited papers in our [citation index](papers/CITATIONS.md), in citation order. Open a paper to see which part of the original study the small-model experiment covers.

| Paper | Key insight | Fork |
| --- | --- | --- |
| [InstructGPT](papers/instructgpt/) | People can rank two answers to the same prompt. A reward model can learn from the gap between their scores. | `grad fork openfrontier/instructgpt` |
| [DeepSeek-R1-Zero](papers/r1-zero/) | A program can check the final answer and its format while leaving the model free to find its own solution. | `grad fork openfrontier/r1-zero` |
| [DeepSeekMath · GRPO](papers/grpo/) | Sample several answers to one question and use their average reward as the baseline. This removes the need for a separate critic. | `grad fork openfrontier/grpo` |
| [Direct Preference Optimization](papers/dpo/) | Train directly on chosen and rejected answers by measuring how their relative odds change from the starting model. | `grad fork openfrontier/dpo` |
| [Toolformer](papers/toolformer/) | Keep a tool call as a training example when its result makes the next words easier to predict. | `grad fork openfrontier/toolformer` |
| [Constitutional AI](papers/constitutional-ai/) | Give a model a written principle, ask it to critique its draft, then train on the revision. | `grad fork openfrontier/constitutional-ai` |
| [Helpful and Harmless RLHF](papers/hh-rlhf/) | The answer people find most helpful can also be the one they judge least safe. Collect both judgments. | `grad fork openfrontier/hh-rlhf` |
| [FLAN](papers/flan/) | Describing many tasks in ordinary language helps a model follow instructions for tasks it has never seen. | `grad fork openfrontier/flan` |
| [Scaling Instruction-Finetuned Language Models](papers/flan-t5/) | Mix worked solutions with short answers so the model learns when to explain and when to stop. | `grad fork openfrontier/flan-t5` |
| [DAPO](papers/dapo/) | Groups where every answer earns the same reward give no signal about which answer to prefer. Sample another question. | `grad fork openfrontier/dapo` |
| [Self-Instruct](papers/self-instruct/) | Start with a few human-written tasks and use the model to generate and filter new instruction examples. | `grad fork openfrontier/self-instruct` |
| [Let’s Verify Step by Step](papers/process-supervision/) | Grading each step can pinpoint the first mistake even when the final answer happens to be right. | `grad fork openfrontier/process-supervision` |
| [LIMA](papers/lima/) | A small set of carefully chosen demonstrations can teach a pretrained model how to use what it already knows. | `grad fork openfrontier/lima` |
| [Dr. GRPO](papers/dr-grpo/) | A fixed token budget gives long and short mistakes the same penalty per token for the same advantage. | `grad fork openfrontier/dr-grpo` |

**[Browse all 250 papers by topic →](papers/INDEX.md)**

## Contributing

Found a bug in a loss function, a grader that rejects a correct answer, or a paper we’re missing? [Open an issue](https://github.com/Gradiated/OpenFrontier/issues) or send a pull request. A tiny example that demonstrates the difference makes a great test.

If you’ve run a comparison, share the baseline, your change and the held-out results. A result that disagrees with the paper is useful too. See the [contributing guide](CONTRIBUTING.md) for what to include.

---

Maintained by [Gradiated](https://gradiated.com) and [contributors](https://github.com/Gradiated/OpenFrontier/graphs/contributors). Code is released under the [MIT license](LICENSE). Papers, datasets and models retain their own licenses.
