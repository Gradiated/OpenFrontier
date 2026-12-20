# Training guide

Choose a [paper](INDEX.md) and [install Grad](../README.md#install-the-paper-cli). Each fork is a regular Python project. Git tracks edits. The scripts use the Grad SDK for model sampling and updates.

```sh
grad fork openfrontier/dr-grpo
cd dr-grpo
grad run train.py --plan
grad run train.py --check
grad run ablation.py --check
```

Review the code before running it. Both flags run Python. The plan binds the arguments, checks files and prints the configuration. The check runs the loop and tests on synthetic responses. Neither mode starts a model or estimates accuracy.

## Make a comparison

In [train.py](dr-grpo/train.py), change `group_size=4` to `group_size=8`. Edit one question and answer in `datasets/math-reasoning/train.jsonl`. Repeat the check and compare the sampling settings and input hash. To swap datasets, add `datasets/mine/train.jsonl` and set `dataset="mine"` in the same function. The [reward function](../environments/math-reasoning/environment.py) stays the same.

For a new experiment, copy [ablation.py](dr-grpo/ablation.py) and pass a dictionary of labels and keyword arguments to `main()`. The [longer answer comparison](dr-grpo/long_answers.py) changes only the token budget. You can also import `train` directly and supply your own trainer and tasks. Running `uv run --with-requirements requirements.txt python train.py --check` exercises the same code as the CLI.

Ordinary supervised and preference training reads records directly. For interactive tasks, a Python adapter defines the behavior, or a native Harbor package supplies the tasks, workspace and tests together. See [environment isolation](../environments/README.md#what-the-agent-sees). Keep evaluation data separate.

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

Training uses real compute and can incur charges. Check the per-comparison budget in the script. Keep the terminal open. To run on your machine, start `grad local up -d`, pass `--local` to each script and use `grad --profile local` for dataset imports.

```sh
grad login
grad run ablation.py --plan
grad run ablation.py
grad datasets import benchmark math500
grad run benchmarks/math500/benchmark.py --latest --limit 8 --plan
grad run benchmarks/math500/benchmark.py --latest --limit 8 --wait
```

Import the full held-out split once per workspace. The evaluation has its own sampler budget. The driver records the plan, run IDs and exports in `.grad/runs/`. Only a complete comparison replaces `.grad/latest.json`. To score older models, replace `--latest` with `--models first@1,second@1` using the exact artifact references. Evaluation plans and scores go in `.grad/evals/`. Treat an eight-question run as a pipeline check.

## Updating an existing fork

Keep your old fork. Create a fresh fork in another directory and transfer your edits to the Python functions, training rows and benchmark scripts. Earlier preview manifests are no longer read. In this repository Git links refer to shared sources. Grad copies those sources into independent, editable files when you fork.
