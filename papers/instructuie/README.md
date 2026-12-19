<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING &nbsp; / &nbsp; REDUCED STUDY</sub>

# InstructUIE

Xiao Wang et al.

<p>
  <a href="#fork-with-grad"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2304.08085"><img src="../../docs/assets/instructuie-arxiv.svg" alt="arXiv 2304.08085"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can one model read several annotation schemes?

The sentence “Milo lives in Rome” contains a person, a city and a relation. The requested schema tells the model which one to return.

## What the fork runs

Mix entity and relation prompts with explicit output fields. The fork teaches text spans on four examples and omits the full task collection.

**Try this.** Ask for the same fields in reverse order. Score exact spans and field order separately.

## Quickstart

From the root of an [OpenFrontier clone](https://github.com/Gradiated/OpenFrontier#quickstart), run `uv run verify.py instructuie` to check the code with synthetic responses.

### Fork with Grad

[Install the paper CLI](https://github.com/Gradiated/OpenFrontier#install-the-paper-cli) to get a standalone training folder.

```sh
grad papers fork instructuie && cd instructuie
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [extraction tasks](../../environments/extraction/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
