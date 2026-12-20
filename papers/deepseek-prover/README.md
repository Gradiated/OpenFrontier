<sub>2024 &nbsp; / &nbsp; REASONING &nbsp; / &nbsp; REDUCED STUDY</sub>

# DeepSeek-Prover

Can one proof supply a second theorem to practice?

[![arXiv](https://img.shields.io/badge/arXiv-2405.14333-b31b1b)](https://arxiv.org/abs/2405.14333) · [DeepSeek-Prover: Advancing Theorem Proving in LLMs through Large-Scale Synthetic Data](https://arxiv.org/abs/2405.14333)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Extract the intermediate claim as a smaller goal. Keep the original hypotheses and train on both the subgoal and the complete proof.

These are authored Lean examples for the supervised stage. Check new proofs in Lean before adding them. MATH500 only tests transfer to informal math.

| Run | [Settings](experiments.py) |
| --- | --- |
| complete | `enabled=False` |
| subgoals | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/proofs/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py deepseek-prover` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/deepseek-prover && cd deepseek-prover
grad run train.py --plan
grad run train.py --check
grad run train.py
```

Use [math500](../../benchmarks/math500/) as a separate transfer check. Import it once per workspace and inspect the evaluation budget before running.

```sh
grad datasets import benchmark math500
grad run benchmarks/math500/benchmark.py --latest --limit 8 --plan
grad run benchmarks/math500/benchmark.py --latest --limit 8 --wait
```
