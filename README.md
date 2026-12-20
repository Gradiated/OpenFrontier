<p align="center">
  <img src="docs/assets/openfrontier.svg" alt="OpenFrontier" width="100%">
</p>

<h3 align="center">Research you can fork.</h3>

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
  <a href="papers/README.md"><b>Training guide</b></a> ·
  <a href="#contributing"><b>Contributing</b></a>
</p>

<p align="center">
  <a href="https://gradiated.com/papers/dr-grpo/"><img src="docs/assets/demo.gif" width="75%" alt="Fork Dr. GRPO at step 32, double the group size in Python and watch the new reward curve branch from the original."></a>
</p>

OpenFrontier contains **250 editable research projects**. [Find a paper](https://gradiated.com/papers/), open its Python training loop and try a change. The demo above illustrates the workflow with simulated curves. A paper can have runnable code before anyone publishes a result.

## Quickstart

<a name="install-the-paper-cli"></a>

[Dr. GRPO](https://gradiated.com/papers/dr-grpo/) trains a model to solve math problems. For each question, the model tries four answers and learns from the differences in their rewards. **What happens if you give it eight tries?**

### 1. Pick a checkpoint

Use a [project-aware Grad build](https://github.com/Gradiated/grad/pull/280) and [uv](https://docs.astral.sh/uv/). Start from base weights for free, even if nobody has published a checkpoint.

```bash
grad fork openfrontier/dr-grpo
cd dr-grpo
grad run train.py --check
```

This runs trusted Python on synthetic responses. Review downloaded code before running it.

**Already have a published run?** From the directory where you want a new fork, list the available checkpoints instead.

```bash
grad runs list openfrontier/dr-grpo
```

For a published 100-step run named `dr-grpo` with step 32 available, the command below prepares a child with 68 updates remaining. Use an empty destination and substitute an available name and step.

```bash
grad fork openfrontier/dr-grpo --run dr-grpo --step 32
cd dr-grpo
```

Your folder contains the Python training loop, the dataset, the environment and the benchmarks used by the original run.

### 2. Change one line

Open [train.py](papers/dr-grpo/train.py) and double the number of answers per question.

```diff
-        group_size=4,
+        group_size=8,
```

### 3. Train your fork

Sign in once with `grad login`. Running the script starts paid training in your Grad Cloud workspace. Keep your terminal open. The Python driver runs on your machine.

```bash
grad run train.py
```

A base fork compares GRPO and Dr. GRPO for four updates each. A checkpoint fork continues just the selected variant. On a compatible terminal the dotted series follows the original beyond the fork. Run `grad runs compare` inside the checkpoint fork to compare the new child with its parent.

### 4. Test on unseen problems

For checkpoint forks, the publisher must also share the original final adapter. For a base comparison, omit `--compare-parent`. Evaluate both final checkpoints on the same [MATH500](benchmarks/math500/) questions. Start with eight to check the workflow, then remove `--limit 8` for all 500. Evaluation is billed separately.

```bash
grad datasets import benchmark math500
grad run benchmarks/math500/benchmark.py --latest --compare-parent --limit 8 --wait
```

## Share your experiment

In the console, open **Projects**, select runs and choose **Share**. A view link shows live curves. To offer a checkpoint, review the captured source, dataset and redistribution rights before granting access. Revocation blocks new copies. It cannot recall existing ones.

For Git, use `grad runs export RUN_ID` and inspect the files in `runs/` before committing. Keep `.grad/` local. In a clone of this repository, `grad projects list` discovers every paper offline.

## Papers

[Browse all 250 papers](papers/INDEX.md) or pick an idea below. Use `grad fork` with just the project name to start from the base model. To continue from a checkpoint, open the paper’s runs and choose **Fork**.

| Paper | Key insight | Fork project |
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

If you’ve run a comparison, include a link to your run, explain what you changed and share the held-out results. A result that disagrees with the paper is useful too. See the [contributing guide](CONTRIBUTING.md) for what to include.

---

Code is released under the [MIT license](LICENSE). Papers, datasets and models retain their own licenses.
