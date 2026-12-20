# Environments

In a paper fork, the dataset supplies the work and the environment defines what happens during an attempt. You can change either independently.

- **Training on examples** such as demonstrations or preference pairs needs only a [dataset](../datasets/).
- **Trying a task** needs a way to act and score the result. In Dr. GRPO, [one row](../datasets/math-reasoning/train.jsonl) supplies the question and reference answer. [The Python environment](math-reasoning/environment.py) asks for a boxed answer and scores it. In [Line World](line-world/environment.py), each attempt also has a position that changes after each move.
- **Working in a sandbox** starts from a [Harbor task](https://docs.harborframework.com/tasks/overview). It already contains the instruction, workspace definition and verifier. Pass it directly to Grad without a second set of rows.

Every directory here also works as a standalone Harbor package. A paper fork that uses Python with a separate dataset pulls only the adapter from that package. You can edit the training rows without rebuilding anything.

## Try one

From an OpenFrontier clone, inspect the [math instruction](math-reasoning/instruction.md) and [verifier](math-reasoning/tests/test.sh). With Docker running, check the reference solution using the upstream Harbor CLI.

```sh
uvx --from harbor==0.30.0 harbor run -p environments/math-reasoning -a oracle
```

To inspect the same package through Grad, use `grad envs verify environments/math-reasoning`. For an independent copy, run `grad envs pull grad/math-reasoning` in a fresh directory.

If local tasks share a Docker build, link the whole `environment/` directory so Grad can track the build context. You can also share `instruction.md` and `task.toml` through file links.

## Local Compose tasks

Define the primary service in the top-level `services` mapping. Use `include` for supporting services and `extends.file` for shared defaults. Nested projects can share manifests under the root Compose directory. An include can set `project_directory: ../worker` within the task suite. A nested `extends.file: base.yaml` then reads `worker/base.yaml`.

Compose runs on the machine that starts the task, even with a cloud trainer. Grad checks `[environment.env]` in `task.toml` first, then your shell, then the project's `.env`. An included project fills in missing values from its own `.env` or the explicit `include.env_file` list. Paths in that list are relative to the parent project. When you supply multiple files, later ones can read variables from earlier ones. The plan lists variable names. Keep private values out of the repository.

For `include`, `extends` or escaped closing brackets in verifier ignore rules, use the Python SDK from the Grad revision in the [quickstart](../README.md#quickstart). Grad checks that the installed SDK can read your ignore rules and apply resource limits to imported services before starting a run. From a checkout of that Grad revision, run

```sh
uv venv --python 3.12 .venv-compose
uv pip install --python .venv-compose/bin/python ./sdks/python
export GRAD_PYTHON="$PWD/.venv-compose/bin/python"
```

Return to your paper or benchmark directory in the same shell. Install any extra dependencies your driver needs into this environment.

- **Builds** can use a parent directory or additional local contexts inside the task suite. If `environment/` is a link, `build: ..` refers to the parent of its target. Check out remote build sources locally or use a pinned image. If a variable switches a named context from one service to another, `grad train --plan --json` records the resolved mapping in `compose_context_sha256` separately from the file hashes.
- **Ignore rules** determine which files Grad fingerprints in a Docker build context. For `Dockerfile.worker`, a sibling `Dockerfile.worker.dockerignore` takes precedence over `.dockerignore`. Exclude `.git`, `.venv` and `__pycache__` there unless the build needs them.
- **Bind mounts** expose the whole directory. Editing `app/.venv/bin/tool` changes the fingerprint when you mount `./app:/app`. Use literal relative paths. The Docker provider requires all host binds, including those from imported services, to stay under the root Compose directory. A fresh checkout can declare `./output:/output` before the directory exists. Docker creates it at launch.

## Verifier files

Grad uploads `tests/` as an archive. File links can point to files the verifier creates later inside that directory. Plans now reject nested directory links selected for upload because the uploader silently skips them. If an existing task links `tests/fixtures` to another directory, copy the fixtures in or link the whole `tests/` directory instead.

After skipping default directories such as `.venv`, the uploader checks directory links before applying `.dockerignore`. Remove any link to an outside directory even if its name appears there. To exclude a broken `tests/.venv` link, add `.venv` to `tests/.dockerignore`. A trailing slash matches directories and misses a broken link.

For a package others can pull or fork from Git, commit regular files with UTF-8 paths. Grad reports symlinks and submodules in the selected package and stops before writing a partial checkout.

## Training and evaluation

The portable task asks an agent to solve the starter set as one batch. The agent gets the public inputs in `/workspace/inputs.json` and writes `/workspace/answers.json`. The verifier scores the fraction matching the references. For example, the line world task accepts move sequences. The math task expects final values as strings. These are small, deterministic integration checks. Exact wording is a poor metric for an open-ended task like summarization.

For training on rows, a fork gets just the Python behavior from this directory. The 15 adapters declare `adapter = "environment.py"` in their Harbor metadata. The JSONL records come from [datasets](../datasets/). Change a record and rerun. No Harbor export is involved. SFT and preference training can read records directly.

For a native task, point the SDK at the directory or suite. For a local Harbor manifest install `harbor==0.30.0` alongside the pinned SDK. Task directories must be siblings of the manifest or under `tasks/`, with names and content digests matching the manifest. Grad reads only listed tasks. Remote registry resolution is outside this loader.

```python
import grad

env = grad.HarborEnvironment.from_source("benchmarks/repair-suite/tasks/median")
try:
    results = env.verify_oracle(check_baseline=True)  # local Docker
finally:
    env.provider.close()
```

With a policy, both paths use `env.rollout_groups(policy, env.tasks, group_size=8)`. For sandbox training, select a task directory or suite in a fork's `environment` field and remove `dataset`. Use a training loop that supports tool turns. Run `grad envs verify PATH` for structure and add `--oracle --check-baseline` for execution.

### What the agent sees

The policy sees prompts, messages and tool observations. The verifier gets the reference answer and private metadata. The synthetic policy used by `--check` deliberately reads references to manufacture correct and incorrect answers. Never use its reward to judge a model.

For stateful tasks, put a fixture ID or immutable snapshot reference in `seed`. Trusted setup restores it to a new workspace for every attempt. Keep the handle across turns. Grade before teardown and clean up partial setup failures. See [the notebook](memory/environment.py) and [the database task](../benchmarks/repair-suite/tasks/analytics/). Sharing an image is fine. Sharing a writable volume, host checkout or database breaks isolation.

Arbitrary local Python can read your files. Review code and Docker contexts before execution. Use only public inputs in the agent image. Keep the checkout, tests, solutions, reference data and credentials off agent mounts. Harbor uploads tests after the last turn. In-container grading assumes the agent has stopped and code under test is trusted. Use an isolated external verifier for adversarial workloads.

## Using your own codebase

Start with one bug that has already been fixed. Check out the commit before the fix, install its dependencies and give the agent the original issue. Keep the patch and regression test out of the checkout and its Git history. Verify that the unchanged checkout fails, the known fix passes and previously passing tests still pass. For independent grading, apply the agent's diff to a clean checkout and run the tests there.

Build the shared setup once. Each task can reuse the same pinned image and supply a different issue and verifier. If tests need a database, use [Docker Compose](https://docs.harborframework.com/tasks/multi-container) with a `main` workspace and only the services required by the test. Give each trial fresh data. For local Docker, an internal Compose network allows service discovery. Harbor 0.30.0's `no-network` setting also disconnects `main` from the other services.

Choose the [agent](https://docs.harborframework.com/agents/custom-agents) when running the tasks. A [benchmark](../benchmarks/) might pick ten tasks for pull requests and a hundred for nightly checks. Switching agents leaves both sets intact.

Try the [analytics fixture](../benchmarks/repair-suite/tasks/analytics/). The bug counts events across all projects. The verifier switches the active project in PostgreSQL and checks the corresponding counts in ClickHouse. Two concurrent attempts each create the same tables, so sharing a database breaks the check.

```sh
uvx --from harbor==0.30.0 harbor run -p benchmarks/repair-suite/tasks/analytics -a oracle -k 2 -n 2
```

Both rewards should be one. The fixture uses disposable databases on an internal Docker network with no published ports. Use only synthetic data. This tests workspace isolation and grading with a known patch. To measure a coding agent, run the same tasks with that agent and keep its traces.

## Export a portable task

In this repository, edit [the math dataset](../datasets/math-reasoning/train.jsonl). To publish a new **standalone Harbor sample**, regenerate the snapshot. CI checks the snapshot for drift.

```sh
python3 environments/pack_harbor.py environments/math-reasoning
python3 environments/pack_harbor.py --check environments/math-reasoning
```

The generated files are `tasks.jsonl`, `environment/inputs.json`, `tests/expected.json` and `solution/answers.json`. Only fields explicitly listed in `task.toml` enter the build context. These files are readable by anyone with the repository. Never export private data here.

The math adapter scores a free-form answer with math equivalence, including boxed numbers. The standalone verifier expects an ordered JSON array of final strings and checks trimmed equality. For example, `391` is correct on both paths, while `\boxed{391}` only works in Python. Report the two protocols separately.

An independent environment pull takes its snapshot with it. To change that standalone copy, edit its `tasks.jsonl` and run `python3 pack_harbor.py .` there. For a new task, create a directory containing only `tasks.jsonl` and use `python3 environments/pack_harbor.py --init PATH` from the clone. The scaffold shares an editable exact-match scorer between Python and Harbor.

## Catalog

- [Evidence search](evidence-search/) · follow a name from a design credit to a birth record
- [Repository repair](repo-repair/) · fix a counting bug, with passing and failing attempts
- [Math reasoning](math-reasoning/) · single-turn Python task
- [Instructions](instructions/) · categories and demonstrations
- [Preferences](preferences/) · chosen and rejected answers with optional scores
- [Translation pairs](translation-pairs/) · contrastive translation examples
- [Worked math](worked-math/) · final answers, reasoning traces and optional counterexamples
- [Summary comparisons](summaries/) · Choose between a faithful short account and a plausible mistake. Compare section summaries with the final account.
- [Code edits](code-edits/) · Train on a commit message, the original code and the edited program. Generated code is never executed.
- [Multilingual instructions](multilingual/) · Compare an English-only sample with a mixture of parallel instructions.
- [Multiple feedback dimensions](feedback/) · Separate helpfulness from privacy and permission. Each pair includes two independent scores and a specific correction.
- [Information extraction](extraction/) · Turn a sentence and an extraction schema into labeled spans or relations.
- [Proof decomposition](proofs/) · Study how a short intermediate lemma can make the final proof easier. Targets are Lean text and require a separate Lean check.
- [Document search](search/) · Issue a search query, read the matching note, then answer with the name from that note. The local corpus makes retrieval repeatable.
- [Arithmetic tool](arithmetic-tool/) · Send a small integer expression to a calculator, read the result, then give a final answer. The parser accepts two operands and one operator.
- [Line world](line-world/) · Move a token along a number line using left and right actions. Feedback after each move shows the current position.
- [Editable memory](memory/) · Write one fact to a per-episode notebook. A second turn tests whether that fact helps answer a question.
