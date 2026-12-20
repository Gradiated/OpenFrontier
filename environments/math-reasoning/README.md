# Math reasoning

Solve a math problem in one turn. The model sees the question and returns a boxed answer. A deterministic verifier compares the answer with a held-back reference.

## Contract

Supply tasks with a prompt and expected output. A correct answer earns one point. Incorrect or missing answers earn zero. The same task works with different sampling policies.

## Inspect locally

[environment.py](environment.py) builds a Python Grad environment. Use this adapter for per-question training without Docker. The [Harbor task](instruction.md) evaluates a batch of final answers. Run `uvx --from harbor==0.30.0 harbor run -p . -a oracle` in this folder to check the reference solution in Docker.

## Train on your own questions

In a paper fork, edit only `datasets/math-reasoning/train.jsonl`. This standalone Harbor export includes a generated [snapshot](tasks.jsonl). In an independent environment pull you can change that snapshot and run `python3 pack_harbor.py .` to refresh its verifier and oracle. Each JSON line needs a string prompt and answer, with an optional teacher hint. The 16 included arithmetic tasks are synthetic fixtures. Replace them with a representative training split before comparing methods.

[train.py](train.py) runs one update with a $1 trainer cap. For Cloud, run `grad login` once, then `uv run --no-project --with-requirements requirements.txt train.py`. For the local stack, start `grad local up -d` and set `GRADIATED_PROFILE=local`.
