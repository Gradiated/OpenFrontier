from grad.training import DEFAULT_SAMPLING, synthesize


def build(tasks, ask):
    seeds = [t.prompt for t in tasks]
    replies = ask(seeds, 0)
    followups = ask(
        [
            f"Question: {q}\nAnswer: {a}\nWrite one follow-up question a user might ask."
            for q, a in zip(seeds, replies)
        ],
        1,
    )
    chats = [
        f"User: {q}\nAssistant: {a}\nUser: {f}"
        for q, a, f in zip(seeds, replies, followups)
    ]
    return list(zip(seeds, replies)) + list(zip(chats, ask(chats, 2)))


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    synthesize(trainer, tasks, steps, sampling, build)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"baize": {}}
    return run(
        train,
        runs=runs,
        name="baize",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
