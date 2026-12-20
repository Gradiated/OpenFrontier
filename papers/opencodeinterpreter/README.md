<sub>2024 &nbsp; / &nbsp; AGENT TRAINING &nbsp; / &nbsp; REDUCED STUDY</sub>

# OpenCodeInterpreter

Does a failed assertion make the next edit easier?

[![arXiv](https://img.shields.io/badge/arXiv-2402.14658-b31b1b)](https://arxiv.org/abs/2402.14658) · [OpenCodeInterpreter: Integrating Code Generation with Execution and Refinement](https://arxiv.org/abs/2402.14658)

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes?

Keep the bad program and the repair fixed. Show the observed and expected outputs to just one student.

Recorded execution feedback isolates the correction step. The trainer never executes arbitrary generated Python.

| Run | [Settings](experiments.py) |
| --- | --- |
| blind-repair | `enabled=False` |
| feedback | `enabled=True` |

Read the [training code](train.py) alongside the [starter dataset](../../datasets/code-edits/). The small synthetic examples check the implementation. Published scores have not been reproduced.

## Quickstart

Run `uv run verify.py opencodeinterpreter` from the repository root for an offline check with synthetic model outputs.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) and [uv](https://docs.astral.sh/uv/). Review the files and cost cap before starting paid training.

```sh
grad fork openfrontier/opencodeinterpreter && cd opencodeinterpreter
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
