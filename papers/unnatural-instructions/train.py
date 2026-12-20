from grad.training import DEFAULT_SAMPLING, synthesize


def build(tasks, ask):
    examples = "\n".join(t.prompt for t in tasks)
    generated = ask(
        [
            f"Examples:\n{examples}\nWrite a new {t.metadata['category']} instruction. Output only that instruction."
            for t in tasks
        ],
        0,
    )
    replies = ask(generated, 1)
    rewrites = ask(
        [
            f"Paraphrase this request without changing its answer: {q}"
            for q in generated
        ],
        2,
    )
    return list(zip(generated, replies)) + list(zip(rewrites, replies))


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    synthesize(trainer, tasks, steps, sampling, build)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"unnatural-instructions": {}}
    return run(
        train,
        runs=runs,
        name="unnatural-instructions",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
