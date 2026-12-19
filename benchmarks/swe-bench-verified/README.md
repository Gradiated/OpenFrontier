# SWE-bench Verified

Can the agent repair a real repository using only the issue description and the checkout? This package uses [Harbor’s 500-task revision 2](https://hub.harborframework.com/orgs/swe-bench/datasets/swe-bench-verified/2). Each task supplies its own base repository, environment, tests and reference patch.

## Start with one issue

Run from this directory. The first command downloads the task files. Read the Dockerfiles and tests before executing them on a machine set up for isolated builds. Some tasks allow network access and download large images.

```sh
uv run prepare.py
grad envs verify tasks
grad eval --models "$MODEL" --benchmark . --limit 1 --plan
```

Replace `--plan` with `--wait` to run the Grad bash agent. The sampler cap excludes local compute and image storage. The default 30 turns and $2 sampler cap are for trying a small subset. Review both before attempting the full set.

Report the fraction resolved, exact subset, agent, model, tools, turn limit, failures and Harbor revision. Keep runs with the original OpenHands agent separate. A single issue can validate an integration but cannot estimate performance across the suite.
