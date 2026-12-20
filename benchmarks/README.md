# Benchmarks

A benchmark answers a question about a model or agent. Can it solve held-out math problems? Can it fix the last ten regressions in your repo? Start with a set of tasks and a rule for combining their scores. Each [Harbor task](https://docs.harborframework.com/tasks/overview) includes its own environment, instructions and verifier.

A single task can belong to multiple [datasets](https://docs.harborframework.com/datasets/create-a-dataset). For example, a fast check on every commit might use ten tasks from a longer nightly suite. Both can point to the same tasks. A paper can train on [math reasoning](../environments/math-reasoning/) and evaluate on both [MATH500](math500/) and [GSM8K](gsm8k/). Keep held-out examples out of training.

Direct benchmarks keep the source repository, configuration, commit, split, score name and validator in the same file as sampling settings. Choose a supported validator in that file. [Read the grading code](https://github.com/Gradiated/grad/blob/de7686a25d3d74dc1d855980c2a4f98e52a184a2/cli/src/commands/benchmark.py) or edit [score.py](score.py) for the Harbor export. Grad never imports a downloaded Python grader during planning.

Import the full benchmark once into a fresh Grad dataset. The sampler checks the import job for version 1 against the pinned source. Later versions may include extra rows. If you appended data, select the original import with `--dataset-version 1`. For a quick comparison, put `--limit 8` on `grad eval` and leave the import complete.

Keep IFEval and AIME held out even though their publishers call the split `train`. Check for overlap when bringing your own training data. A source pin cannot detect questions manually copied between datasets.

## Try MATH500

**For a paper comparison**, follow the [direct-answer protocol](math500/). Grad sends one prompt per question with no shell access. Each folder's `benchmark.toml` sets the sampling parameters for `grad eval`.

**For a coding agent**, build a [Harbor dataset](https://docs.harborframework.com/datasets/create-a-dataset) from a pinned split. From an OpenFrontier clone, run the following to inspect two problems and check that an agent submitting nothing gets zero. Building downloads data from Hugging Face. The second command needs Docker.

```sh
uv run benchmarks/build.py math500 --limit 2 --out .grad/math-sample
uvx --from harbor==0.30.0 harbor run -p .grad/math-sample -a nop
```

Open `.grad/math-sample/math500-000001/instruction.md`. Each question gets a fresh workspace. The agent writes its response to `/workspace/answer.txt`. The verifier reads the answer key from `tests/` after the attempt. Anyone with the generated files can read the key. Keep them outside the agent's checkout.

Replace `nop` with your agent. Omit `--limit` and choose a new output directory for the full split. The generated `dataset.toml` pins each task by content digest. Use `grad.load_harbor(".grad/math-sample/dataset.toml")` to verify those pins and load only listed tasks. Passing the directory instead discovers all local tasks, including edits and unlisted tasks. No Hub publication or Grad account is required. Check the dataset's license before redistributing any files.

Report the two protocols separately. A shell agent can use Python to solve a problem. Grad's direct-answer token limit and temperature do not apply to a Harbor agent.

## What to pin

- **Examples.** Each [benchmark.toml](gsm8k/benchmark.toml) identifies the upstream repository, revision, configuration, split and validator. [records.py](records.py) formats questions and references using the [Grad import rules](https://github.com/Gradiated/grad/blob/726c109015eeff7443e5994217ec1781bbe3e7c2/server/trainer/grad_trainer/benchmarks.py).
- **Scoring.** [score.py](score.py) grades one answer. A missing or empty submission earns zero. Harbor [averages rewards](https://docs.harborframework.com/datasets/metrics) across tasks. For IFEval we first compute the fraction of constraints met per prompt. Report that separately from strict accuracy.
- **Run settings.** When sharing a result, include the manifest, agent and model revisions, tool access, sampling settings, attempts, limits and failure count. Mark any subset as a sample. Save the per-task outputs so someone else can check the score.

## Catalog

- [MATH500](math500/)
- [AIME 2024](aime24/)
- [AIME 2025](aime25/)
- [GSM8K](gsm8k/)
- [MMLU](mmlu/)
- [MMLU PRO](mmlu_pro/)
- [ARC CHALLENGE](arc_challenge/)
- [ARC EASY](arc_easy/)
- [HELLASWAG](hellaswag/)
- [WINOGRANDE](winogrande/)
- [TRUTHFULQA MC1](truthfulqa_mc1/)
- [BOOLQ](boolq/)
- [OPENBOOKQA](openbookqa/)
- [COMMONSENSE QA](commonsense_qa/)
- [IFEVAL](ifeval/)

## Agent benchmarks

For an agent, each benchmark supplies a `tasks/` directory of Harbor tasks. The protocol declares `interaction = "harbor"`, a turn limit and mean aggregation. Grad defaults to bash tools. `grad eval --benchmark NAME --models "$MODEL" --plan` inspects the local files without starting a model or Docker. Review the build contexts and tests first. `--wait` runs the workspaces locally and sends prompts, trajectories and scores to the selected Grad workspace. The sampler budget covers model use only.

- [Two-hop lookup](two-hop/) and [repository repairs](repair-suite/) include two held-out tasks each.
- [HotpotQA](hotpotqa/) and [SWE-bench Verified](swe-bench-verified/) download the pinned data when you run their `prepare.py` files.
