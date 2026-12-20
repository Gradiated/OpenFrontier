# Training records

Run `grad datasets pull openfrontier/preferences --out datasets/preferences` to get a local copy. To train with it, set `dataset="preferences"` in a fork’s `train.py` and run `grad run train.py --plan`. The plan reads the file without uploading it. Changes to `train.jsonl` change the input hash.

- [Instructions](instructions/train.jsonl) need a prompt and an answer. Extra fields are available on `task.metadata`.
- [Preferences](preferences/train.jsonl) also need a rejected answer. [Ranked answers](ranked-answers/train.jsonl) include candidate replies and synthetic rewards.
- [Recorded actions](repo-repair-traces/train.jsonl) have messages, tool definitions and a pass label. Training can imitate an existing trajectory without running the underlying service.

All starter records are synthetic. Replace them with data suitable for the question you want to test. Keep evaluation tasks out of the training split.

For a new interaction, choose an [environment](../environments/). A Python adapter can read compatible records from a dataset. A sandbox task carries its own instruction, runtime and verifier. A [benchmark](../benchmarks/) fixes the held-out tasks and evaluation settings. Running it with specific policies produces an eval.

## One record, many attempts

```python
import grad

tasks = grad.load_tasks("datasets/math-reasoning/train.jsonl")
```

A simple record is `{"prompt":"3 + 4?","answer":"7"}`. Extra columns are available as private task metadata. A stateful task can also carry `"seed":{"fixture":"db-v2","commit":"<full Git revision>"}`. Environment setup resolves these references and creates a fresh working copy. See [episode isolation](../environments/README.md#what-the-agent-sees).

[Calculator](arithmetic-tool/train.jsonl), [memory](memory/train.jsonl) and [line world](line-world/train.jsonl) are examples with more than one turn.
