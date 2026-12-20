<sub>2025 &nbsp; / &nbsp; REASONING &nbsp; / &nbsp; REDUCED STUDY</sub>

# DeepSeek-Prover-V2

Z. Z. Ren et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2504.21801"><img src="../../docs/assets/deepseek-prover-v2-arxiv.svg" alt="arXiv 2504.21801"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Does an intermediate lemma help finish a proof?

There are two decisions in a proof by decomposition. Pick a useful intermediate fact and show how the goal follows from it. These steps can be taught separately.

## What the fork runs

The cold-start stage uses supplied Lean proof fragments. There is no Lean kernel in this example, so a generated proof still needs verification.

**Try this.** Hide the intermediate lemma at evaluation time and check the complete proof with Lean.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py deepseek-prover-v2` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad fork openfrontier/deepseek-prover-v2 && cd deepseek-prover-v2
grad run train.py --plan
grad run train.py --check
```

Open [train.py](train.py) to change the method. Start with the synthetic [proofs tasks](../../datasets/proofs/train.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `grad run train.py --check`. Review the budget in [train.py](train.py). For Cloud, run `grad login` once, then `grad run train.py`. For a local GPU use `grad local up -d`, `grad run train.py --local --plan` and `grad run train.py --local`.
