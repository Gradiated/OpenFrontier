from grad.training import answer_scores, chat, supervise


def train(trainer, tasks, *, steps=4, criteria=("accuracy", "brevity", "format")):
    def examples(t):
        a, b = t.expected_output, t.metadata["rejected"]
        chats = [
            chat(f"{t.prompt}\nA: {a}\nB: {b}\nPick one for {c}.", label)
            for c in criteria
            for label in "AB"
        ]
        scores = answer_scores(trainer, chats, weights="initial")
        votes = sum(x > y for x, y in zip(scores[::2], scores[1::2], strict=True))
        yield t.prompt, a if votes > len(criteria) / 2 else b

    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"alpacafarm": {}}
    return run(
        train,
        runs=runs,
        name="alpacafarm",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
