<sub>2022 &nbsp; / &nbsp; AGENT TRAINING</sub>

# ReAct

The question asks for a birthplace. The first file only tells you who designed the building.

[![arXiv](https://img.shields.io/badge/arXiv-2210.03629-b31b1b)](https://arxiv.org/abs/2210.03629) · [Authors’ code](https://github.com/ysymyth/ReAct)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What do you do with the name?

A useful trace shows how one observation changes the next action. When the credit says Lin, the agent has a reason to open Lin’s file. A model trained only on the final answer never sees that decision.

The [demonstrations](../../datasets/evidence-search-traces/train.jsonl) contain short notes, shell commands and tool responses. Both runs train on the same successful attempts. `actions` removes just the notes. `react` retains them. The third run in `grad run ablation.py --plan` trains only the last assistant turn with the earlier history still visible.

This is the paper’s supervised comparison at small scale. The starter task uses local notes and bash in place of the paper’s Wikipedia interface. Inspect the tool calls as well as the score. A correct guess and a successful lookup can earn the same point.

## Quickstart

Run `uv run verify.py react` in an OpenFrontier clone to check both the default comparison and the ablations with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review [train.py](train.py) and [experiments.py](experiments.py) before running them. To try the version in a local OpenFrontier clone, run the fork command at its root with `--source .`.

```sh
grad fork openfrontier/react && cd react
grad run train.py --plan
grad run train.py --check
grad run train.py
```

The last command starts paid training. Review the task files before running. The agent uses local Docker and a Grad sampler. Task instructions and evaluation outputs go to your workspace.

```sh
grad run benchmarks/two-hop/benchmark.py --latest --limit 2 --plan
grad run benchmarks/two-hop/benchmark.py --latest --limit 2 --wait
```

[Training data](../../datasets/evidence-search-traces/) · [two-hop](../../benchmarks/two-hop/)

## Try held-out questions

For an offline version of [HotpotQA](../../benchmarks/hotpotqa/), run `uv run benchmarks/hotpotqa/prepare.py --limit 8`, then `grad run benchmarks/hotpotqa/benchmark.py --latest --limit 8 --plan`. Replace `--plan` with `--wait` to run. The article set includes distractors. Compare answer exact match separately from the two starter questions. The paper trained on thousands of successful traces. Replace the tiny demonstration set before drawing conclusions.
