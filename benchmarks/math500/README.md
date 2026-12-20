# MATH500

[HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be) · default · test · [Harbor agent variant](../README.md#try-math500)

Evaluate mathematical reasoning on 500 held-out competition problems. Score one greedy answer per problem and report the fraction correct.

## Protocol

Use the Grad MATH500 benchmark import with its default prompt and answer check. Pin the resulting dataset version. Generate at most 1,024 tokens per problem with temperature zero. Compare models on exactly the same questions.

## Run an evaluation

Import the complete split once in a fresh workspace. Set `MODEL` to a model ID or an exported `name@version`. For a comparison, separate the model references with commas.

```sh
grad datasets import benchmark math500
grad run benchmark.py --models "$MODEL" --limit 8 --plan
grad run benchmark.py --models "$MODEL" --limit 8 --wait
```

Review [benchmark.py](benchmark.py) and [the grader](grading.py) first. Planning executes local Python. Only `--wait` starts a sampler and can incur charges. Omit `--limit 8` to evaluate the full split. Results are the mean of per-example scores.
