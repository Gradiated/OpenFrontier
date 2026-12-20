# Fork a paper

Browse [the complete catalog](INDEX.md) and [install the paper CLI](../README.md#install-the-paper-cli). Start with a working training loop and change one thing. Each example isolates a post-training idea on a small model. Each fork starts with a few synthetic examples. Replace them before drawing conclusions about the method. These examples do not reproduce the published scores.

```sh
grad papers list
grad papers fork dr-grpo && cd dr-grpo && grad train --plan
```

Git fetches the latest OpenFrontier commit. Planning reads local files without signing in or running Python. Review the code and install [uv](https://docs.astral.sh/uv/) before training. The fork’s `requirements.txt` pins the published SDK used to test that revision. Examples marked `torch = true` use PyTorch for the loss.

## What to fork

Try [DPOP](dpop/) to change a preference loss or [MetaMath](metamath/) to change how a dataset becomes training examples. For [ReAct](react/), training reads recorded actions, while evaluation runs a new agent in Docker. The three folders use the same commands.

Open [TTRL](ttrl/train.py) and [MC-GRPO](mc-grpo/train.py) side by side to change how a group earns credit. Both call `group_ppo`. Pass a function that returns one number per valid trajectory to try another estimator. If the experiment needs a different loss, supply your own objective to `rl`.

## Work in Python

A fork gives you an editable `train.py`. Import its functions in a notebook or plug them into a loop you already own. The scripts import [grad.training](https://github.com/Gradiated/grad/blob/feat/forkable-papers/sdks/python/grad/training.py). You can replace a helper with your own function. Use a Python 3.11+ environment with the fork's requirements installed. For a method marked `torch = true`, also install NumPy and PyTorch.

In a Dr. GRPO fork, try these commands after inspecting the source.

```sh
uv run --with-requirements requirements.txt python train.py --check
uv run --with-requirements requirements.txt python experiments.py --plan
uv run --with-requirements requirements.txt python experiments.py --check
```

The Python entrypoints call the Grad CLI for a static plan and add the keyword arguments in Python. They execute local code, even when previewing. Use `grad train --plan` for a data-only preview. Running either script without a preview or check flag starts training. For a smaller run, pass `--max-steps 1 --max-cost-usd 0.50`. The cost limit covers the entire comparison.

To write a comparison in the same directory, call the method directly with an open trainer and tasks, or let `compare` open one trainer per run. This example uses synthetic responses.

```python
from runtime import compare
from train import train
from grad.training import Sampling

compare(
    train,
    check=True,
    runs={
        f"group-{size}": {"sampling": Sampling(group_size=size)} for size in (4, 8, 16)
    },
)
```

To combine methods, choose importable directory names with `grad papers fork dr-grpo --out dr_grpo` and `grad papers fork dapo`. In their parent directory, try a fixed divisor with DAPO’s sampling loop.

```python
from functools import partial
from dr_grpo.train import objective
from grad.training import Sampling, rl


def hybrid(trainer, env, tasks):
    sampling = Sampling(group_size=8)
    loss = partial(objective, max_tokens=sampling.max_tokens)
    rl(trainer, env, tasks, 4, sampling, loss, dynamic=True)
```

## One paper, several experiments

The [citation index](CITATIONS.md) links to all 100 methods and reduced studies. Each paper is a folder. An experiment picks the settings and variants to compare. Each variant trains independently and exports its own checkpoint.

Inside the Dr. GRPO fork, try these in order.

```sh
grad train --plan
grad train --experiment ablation --plan
grad train --experiment ablation
grad datasets import benchmark math500
grad eval --latest --experiment ablation --limit 8 --plan
```

The first plan compares two runs. The second isolates both changes in four runs. For a different question try `--experiment long-answers`. The top-level budget covers the whole selected experiment, including any teacher. Training runs sequentially. Results appear in `.grad/runs/`. Grad updates the per-experiment and overall latest references only after all variants export. Use `--experiment default` to retrieve the main comparison.

To add a comparison, append a section such as this to Dr. GRPO’s `paper.toml`. For a new variant, put its keyword arguments in `experiments.py`. Named comparisons in the manifest only select those variants. All remaining settings inherit from the paper. You can override the model, dataset, environment, benchmarks, step count, group size, token limit and seed. The fork pulls dependencies for every experiment.

```toml
[experiments.only-length]
variants = ["grpo", "fixed-length"]
max_tokens = 512
seed = 42
```

## Bring real data

Each fork includes `uv run runtime/prepare.py --help` for public training splits pinned to a revision. The paper README recommends a compatible source where available. Review its terms, inspect the converted rows, then replace the matching training records. Grad hashes the exact training file at plan time. Use a held-out evaluation split and record the dataset version, decoding settings, input hashes, seeds and checkpoints.

## Pick an experiment

| Paper | What to change |
| --- | --- |
| [DPO](dpo/) | Change how strongly a preference pair moves the model away from its starting weights. |
| [FLAN](flan/) | Hold out a whole task family and compare prompt wordings. |
| [STaR](star/) | Let the student retry a missed problem after seeing the answer. |
| [SimPO](simpo/) | Vary the gap between the scores of two responses. |
| [Constitutional AI](constitutional-ai/) | Change a principle and inspect how the model revises its own drafts. |
| [Dr. GRPO](dr-grpo/) | Separate the length divisor from reward standardization across four variants. |
| [GRPO](grpo/) | Change how many answers compete within a question. |
| [DAPO](dapo/) | Vary asymmetric clipping while resampling groups with uniform rewards. |
| [GSPO](gspo/) | Clip one importance ratio per answer. |
| [CISPO](cispo/) | Clip the weight while preserving the gradient through the token. |
| [RLOO](rloo/) | Compare each answer to the other answers in its group. |
| [VAPO](vapo/) | Change how a small tabular critic assigns credit along an answer. |
| [GKD](gkd/) | Score student rollouts with a larger teacher using sampled JSD. |
| [MiniLLM](minillm/) | Test the reverse-KL signal on student rollouts. |
| [SDFT](sdft/) | Give a frozen copy of the student a private hint. |

## Train and compare

The short examples disable extended thinking so the student can finish an answer within 256 tokens. An RL batch can be skipped if all answers in each group receive the same reward. Watch the terminal for truncation counts. Raise `max_tokens` or change the task difficulty if needed. A training step budget is an upper bound on updates.

- **Grad Cloud.** Run `grad login` once. The SDK asks the CLI to renew your session during training and evaluation. If login is unavailable, set `GRADIATED_API_KEY`. Run `grad train` after reviewing the total trainer cap. Keep the driver running in your terminal.
- **Your machine** uses `grad local up -d`, `grad train --local --plan` and `grad train --local`. GKD and MiniLLM load a teacher on CPU. Allow enough RAM for the teacher's weights.
- **Share your work.** Review the folder for private data, then commit your edits to Git. If you use a uv project, commit its `uv.lock` too. Grad saves the settings, input hashes and exported artifact references for each run under `.grad/runs/`. Share the Git commit, dataset version and exact artifact references with collaborators who have workspace access.

## Continue from a result

Set `model` in `paper.toml` to an exported `name@version` in the same workspace to start from those weights with a fresh optimizer. To compare against the original baseline, keep the same base model and change only the variant. Run `grad eval --latest --limit 8 --plan` inside the fork. Grad reads the last complete set of exports in `.grad/latest.json`, checks your workspace, and previews the first benchmark in `paper.toml`. Add `--benchmark gsm8k` to switch benchmarks, or replace `--plan` with `--wait` to run. Remove the limit for the full benchmark.

## Updating an existing fork

Existing forks keep their own pinned helper code. For the new layout, fork into a fresh directory, copy any edited training rows from `environments/NAME/tasks.jsonl` into `datasets/NAME/train.jsonl`, and reapply your changes to the method and scorer. The new scripts import `grad.training` and the local `runtime` package. Keep the whole directory for native Harbor tasks.

## Swap one component

The fork puts the paper's method in `train.py` and settings in `paper.toml`. It copies the [shared driver](_shared/runtime/driver.py) and the selected [datasets](../datasets/), [environments](../environments/) and [benchmarks](../benchmarks/) from the same commit.

- **Dataset** — Select a folder with `dataset = "preferences"`. Its `train.jsonl` supplies records. Offline methods can train without an environment. A Python environment can read compatible rows from a separate dataset. Sandbox tasks supply their own inputs.
- **Training environment** — A row-based paper reads `datasets/NAME/train.jsonl` and uses `environments/NAME/environment.py` for behavior. Change `dataset` independently in `paper.toml`. Offline methods only need the records. For a native Harbor task or suite, remove `dataset` and select the package under `environments/`. See the [isolation and export notes](../environments/README.md#training-and-evaluation).
- **Benchmark** — A direct protocol pins the source split, revision and validator. Harbor tasks supply their own tests. Use `--dataset-version` for repeated direct comparisons. Use `--json` to save the resolved protocol with the eval.
- **Agent workflow** — Use `--json` on list, fork, plan and train. Use `--source /path/to/OpenFrontier` on list, fork and pull to read a local Git checkout's HEAD. Set `GRAD_PYTHON` to an interpreter with the SDK installed to skip uv.

You can also pull just the pieces you need from any directory.

```sh
grad envs pull grad/math-reasoning
grad datasets pull grad/preferences
grad benchmarks pull grad/math500
grad datasets import benchmark math500
grad eval --benchmark math500 --models "$MODEL" --plan
```

Set `MODEL` to a model ID or comma-separated artifact references. Replace `--plan` with `--wait` to run the eval. Evaluation costs are separate. These benchmarks use Grad samplers, sharing one per base model. Keep the terminal open. Set `GRADIATED_PROFILE=local` to evaluate artifacts in your local workspace. Use `--limit 8` for a quick check.
