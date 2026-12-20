# GSM8K

Evaluate arithmetic reasoning on 1,319 held-out grade-school word problems. Score one greedy answer per problem and report the fraction correct.

## Protocol

Use the Grad GSM8K benchmark import with its default prompt and answer check. Pin the resulting dataset version. Generate at most 1,024 tokens per problem with temperature zero. Compare models on exactly the same questions.

## Run an evaluation

Import the complete split once in a fresh workspace. Set `MODEL` to a model ID or an exported `name@version`. For a comparison, separate the model references with commas.

```sh
grad datasets import benchmark gsm8k
grad run benchmark.py --models "$MODEL" --limit 8 --plan
grad run benchmark.py --models "$MODEL" --limit 8 --wait
```

Review [benchmark.py](benchmark.py) and [the grader](grading.py) first. Planning executes local Python. Only `--wait` starts a sampler and can incur charges. Omit `--limit 8` to evaluate the full split. Results are the mean of per-example scores.
