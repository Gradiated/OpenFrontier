# Contributing to OpenFrontier

A good contribution makes one research question easier to test. Small fixes to losses, task graders and data preparation are welcome. If the code and the paper disagree, point to the equation, figure or passage and show a small input that exposes the difference.

## Add a paper

1. Pick a question the authors tested. Link the paper and the authors’ code. Say which part runs here and what you changed for a smaller model.
2. Start from a similar folder in [the catalog](papers/INDEX.md). Keep the method visible in `train.py`. Use `grad.training` for routine work. Write comparisons as ordinary Python scripts. Pass defaults in the Python call at the bottom of the script.
3. Reuse an [environment](environments/) and a [benchmark](benchmarks/) when they fit. Keep training and evaluation examples separate. Use synthetic starter tasks and link to any external data with its revision and terms.
4. Write a test for something that could silently go wrong. For example, [DPO](papers/dpo/test_objective.py) checks the direction of the gradient and [Dr. GRPO](papers/dr-grpo/test_objective.py) checks the penalty per token.
5. Add an entry to [papers/INDEX.md](papers/INDEX.md). Leave the historical citation ranking intact. Run `uv run verify.py YOUR-PAPER` from the repository root. Run `uv run verify.py all` for changes to shared code. Some examples install PyTorch.

CI always checks the catalog. It runs edited papers and papers that use a changed dataset, environment or benchmark. Resource changes also run the Docker Harbor tests. Shared code, CI changes and unrecognized paths trigger the full suite. README and documentation edits only need the catalog and CI selector tests.

## Manifest compatibility

Run `grad run train.py --plan` inside a fork to inspect the arguments. Planning runs local code. `grad run train.py --check` exercises the training loop with synthetic responses.

Keep Harbor `task.toml` files compatible with TOML 1.0 so Python 3.11 can read them.

## Add an environment

Start with a [Harbor task](environments/README.md). Include an instruction, a reproducible environment, a verifier and a reference solution. Keep answer keys and tests out of the agent image. Add a Python adapter only for methods that need per-example training. Run `uv run tests/test_harbor.py` to validate packaging. With Docker, `CHECK_DOCKER=1 uv run tests/test_harbor.py` checks that an empty workspace scores zero and the reference solution scores one.

## Report a result

Include the paper’s claim, your hypothesis, source commit, model revision, data splits, seeds, settings, hardware, runtime and evaluation command. Show the baseline alongside your change. Link public logs or checkpoints when you can share them. Identify any failures and how the setup differs from the original.

Keep API keys, private data, model weights and generated run directories out of Git. Only share material you have permission to publish.
