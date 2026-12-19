# AIME 2024

[Problem set and revision](https://huggingface.co/datasets/HuggingFaceH4/aime_2024/tree/2fe88a2f1091d5048c0f36abc874fb997b3dd99a) · 30 problems

Can the model get the exact integer, from 000 through 999? Give it one greedy attempt and up to 4,096 tokens. Grade the boxed answer with Grad’s math equivalence check and average across problems. A single correct answer moves the score by 3⅓ percentage points. Keep the per-question results.

The publisher calls the split `train`. Reserve it for evaluation. This short protocol differs from runs that sample many long solutions per question. Check the upstream usage terms before sharing data.

The import needs a Grad server and trainer with this split in their registry. On an older deployment, use MATH500 for the direct comparison or build the Harbor version locally.

```sh
grad datasets import benchmark aime24
grad eval --benchmark . --models "$MODEL" --plan
grad eval --benchmark . --models "$MODEL" --wait
```

Record the imported dataset version. For a smoke test, add `--limit 2` to both eval commands. To measure a shell agent separately, build the Harbor variant with `uv run benchmarks/build.py aime24 --out .grad/aime24` in an OpenFrontier clone.
