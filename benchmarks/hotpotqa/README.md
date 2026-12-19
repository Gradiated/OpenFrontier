# HotpotQA with local search

Each question comes with a small library of articles. Some are useful. Others share a name or a topic with the right answer. The agent searches the articles with bash and writes a short answer.

[HotpotQA](https://arxiv.org/abs/1809.09600) · [Pinned distractor split](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab) · [Original scorer](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py)

## Try two questions

From this directory, review [prepare.py](prepare.py) and run the following. Omit the first limit to prepare all 7,405 validation tasks. Preparing a subset creates a sample in source order. Use a fresh directory to change the selection.

```sh
uv run prepare.py --limit 2
grad envs verify tasks --oracle --check-baseline
grad eval --models "$MODEL" --benchmark . --limit 2 --plan
```

Replace `--plan` with `--wait` to start a paid evaluation. The agent runs against local Docker containers. The oracle writes the reference answer to test the verifier. It performs no retrieval.

Report the mean normalized answer exact match and the number of questions. [Scoring](score.py) ignores case, ASCII punctuation, English articles and extra whitespace. This version does not score supporting evidence or joint F1. The agent can search the supplied articles directly, which differs from ReAct’s Wikipedia interface. Keep the data local and check the upstream terms before redistributing.
