<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# DeepScaleR

If a model will eventually need a long answer, should you pay for that much space on its first try?

[Agentica’s report and model card](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview) · [Training data](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Give the model more room as it learns

The original training run increased the context limit from 8K to 16K and then 24K. Here we can test the order of those changes on a laptop-sized example. Watch what happens to answers that hit the limit.

| Run | First two batches | Next two | Last two |
| --- | ---: | ---: | ---: |
| Fixed | 256 | 256 | 256 |
| Progressive | 128 | 256 | 384 |
| Reverse | 384 | 256 | 128 |
| Long | 384 | 384 | 384 |

The first three rows allow the same total number of tokens. A model can finish early, so compare actual sampled tokens too. `grad run ablation.py --plan` adds the last two rows. The [training loop](train.py) keeps the same model and optimizer through all three stages.

This tests a short rollout schedule with equal stage lengths, group-normalized PPO, Grad’s answer check and no KL penalty. Six batches of arithmetic are useful for checking the loop. They cannot establish a gain on competition math.

## Quickstart

Run `uv run verify.py deepscaler` in an OpenFrontier clone to check both the default comparison and the ablations with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review [train.py](train.py) and [experiments.py](experiments.py) before running them. To try the version in a local OpenFrontier clone, run the fork command at its root with `--source .`.

```sh
grad fork openfrontier/deepscaler && cd deepscaler
grad run train.py --plan
grad run train.py --check
grad run train.py
```

The last command starts paid training. Import the held-out split once in the same workspace. Training and evaluation have separate spending caps.

```sh
grad datasets import benchmark math500
grad run benchmarks/math500/benchmark.py --latest --limit 2 --plan
grad run benchmarks/math500/benchmark.py --latest --limit 2 --wait
```

[Training environment](../../environments/math-reasoning/) · [math500](../../benchmarks/math500/) · [aime24](../../benchmarks/aime24/) · [aime25](../../benchmarks/aime25/)

## Use real training problems

Inside the fork, run `uv run runtime/prepare.py deepscaler --limit 128 --out train.jsonl`. Read a few examples, then replace `datasets/math-reasoning/train.jsonl` with that file. Keep AIME held out and check for overlap. For longer runs raise the generation limit, step count and budget together. The AIME presets use one greedy answer per problem, so compare variants under that protocol separately from the original report.
