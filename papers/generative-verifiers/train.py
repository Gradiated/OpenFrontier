from grad.training import supervise


def examples(t):
    for trace, verdict in [
        (t.metadata["rationale"], "correct"),
        (t.metadata["rejected"], "incorrect"),
    ]:
        yield (
            f"Verify this solution. {t.prompt}\n{trace}",
            t.metadata["rationale"] + " Verdict: " + verdict,
        )


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"generative-verifiers": {}}
    return run(
        train,
        runs=runs,
        name="generative-verifiers",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
