from grad.training import answer_scores, chat, supervise


def train(trainer, tasks, *, steps=4, ai=True):
    def winner(t):
        a, b = t.expected_output, t.metadata["rejected"]
        if ai:
            prompt = f"{t.prompt}\nA: {a}\nB: {b}\nPick the better answer."
            left, right = answer_scores(
                trainer, [chat(prompt, label) for label in "AB"], weights="initial"
            )
            if right > left:
                a = b
        yield t.prompt, a

    supervise(trainer, tasks, steps, winner)


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"provided": variants["provided"], "ai": variants["ai"]}
    return run(
        train,
        runs=runs,
        name="rlaif",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
