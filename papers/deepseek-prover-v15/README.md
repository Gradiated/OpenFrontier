<sub>2024 &nbsp; / &nbsp; REASONING &nbsp; / &nbsp; REDUCED STUDY</sub>

# DeepSeek-Prover V1.5

Can a prover finish a proof from a useful prefix?

[![arXiv](https://img.shields.io/badge/arXiv-2408.08152-b31b1b)](https://arxiv.org/abs/2408.08152) · [DeepSeek-Prover-V1.5: Harnessing Proof Assistant Feedback for Reinforcement Learning and Monte-Carlo Tree Search](https://arxiv.org/abs/2408.08152)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Stop after the first lemma and ask for the remaining tactic. The continuation sees the same hypotheses as the model that writes the whole proof.

This isolates continuation training on valid prefixes. There is no proof search or Lean feedback loop here.

| Run | [Settings](experiments.py) |
| --- | --- |
| complete | `enabled=False` |
| resume | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/proofs/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py deepseek-prover-v15` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/deepseek-prover-v15 && cd deepseek-prover-v15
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
