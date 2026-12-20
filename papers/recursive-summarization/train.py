from grad.training import supervise


def examples(t):
    children = t.metadata["sections"]
    for sentence, summary in zip(t.prompt.split(". "), children, strict=True):
        yield "Summarize: " + sentence, summary
    yield "Combine these summaries: " + " ".join(children), t.expected_output


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"recursive-summarization": {}}
    return run(
        train,
        runs=runs,
        name="recursive-summarization",
        model="qwen/qwen3.5-2b",
        dataset="summaries",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
