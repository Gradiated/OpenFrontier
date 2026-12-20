# Working in this fork

- Read README.md and paper.toml. The editable method lives in train.py. Add named keyword arguments in experiments.py or write a loop using the functions in grad.training. Keep experiments.py importable without side effects. Keep a baseline when testing a change.
- Use `--experiment NAME` with `grad train` and `grad eval --latest` to keep separate comparisons. Run `grad train --plan --json` for a static plan. Python entrypoints use the installed grad CLI for planning.
- Edit training examples only in datasets/NAME/train.jsonl. Change the dataset name in paper.toml to swap files. Python environments supply behavior. Offline methods need only the records.
- Native Harbor tasks supply their own instructions, state and verifier. Remove dataset when using one. Keep held-out tasks separate and keep grading data outside agent workspaces.
- Run a script with --check for synthetic responses or --plan to inspect Python settings. Running a script without either flag can start paid training.
- Check the target and total trainer cap before training. Run only within the user's budget. Evaluation and sampling by external services can have separate costs.
- Preview the last complete comparison with `grad eval --latest --limit 8 --plan --json`. Check the models, dataset version and sampler budget before using `--wait`.
- Share the Git commit, dataset version, run settings and exact artifact versions. Never commit credentials or private tasks.
