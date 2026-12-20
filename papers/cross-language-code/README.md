<sub>2023 &nbsp; / &nbsp; AGENT TRAINING &nbsp; / &nbsp; REDUCED STUDY</sub>

# Cross-language code transfer

Can examples in another language help a Python model?

[![arXiv](https://img.shields.io/badge/arXiv-2308.16824-b31b1b)](https://arxiv.org/abs/2308.16824) · [Can Programming Languages Boost Each Other via Instruction Tuning?](https://arxiv.org/abs/2308.16824)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Solve identical exercises in Python and JavaScript. Alternate languages while keeping the number of examples per step fixed.

JavaScript stands in for the second language. The starter suite tests transfer to Python repairs.

| Run | [Settings](experiments.py) |
| --- | --- |
| python | `enabled=False` |
| bilingual | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/code-edits/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py cross-language-code` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/cross-language-code && cd cross-language-code
grad run train.py --plan
grad run train.py --check
grad run train.py
```

Use [repair-suite](../../benchmarks/repair-suite/) as a transfer check. Review the Dockerfiles and tests before running. The agent uses local Docker and a separately billed sampler. Task instructions and evaluation outputs go to your workspace.

~~~sh
grad envs verify benchmarks/repair-suite/tasks
grad run benchmarks/repair-suite/benchmark.py --latest --limit 2 --plan
grad run benchmarks/repair-suite/benchmark.py --latest --limit 2 --wait
~~~
