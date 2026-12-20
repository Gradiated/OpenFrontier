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


if __name__ == "__main__":
    from runtime import run

    run(train)
