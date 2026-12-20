# Working in this fork

Read README.md and train.py. Keep the baseline when testing a change. Use a separate Python script for a comparison.

- Edit training rows in datasets/NAME/train.jsonl. Change the dataset argument in train.py to swap data. Offline training needs only the records.
- Native Harbor packages supply their own tasks and verifier. Keep held-out tasks separate and grading data outside agent workspaces.
- Review local code first. Use grad run train.py --plan for settings and --check for synthetic responses. Both execute Python. Running without those flags can incur charges.
- Check the target, model and total trainer cap before training. Evaluation has a separate sampler budget. Preview the selected benchmark with --latest --plan before using --wait.
- Share the Git commit, dataset version, settings and exact model versions. Never commit credentials or private tasks.
