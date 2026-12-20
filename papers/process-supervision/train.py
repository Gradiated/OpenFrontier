from grad.training import supervise


def examples(t):
    if t.metadata.get("verdict"):
        yield (
            f"{t.prompt}\n{t.metadata['rationale']}\nIs the last step correct?",
            t.expected_output,
        )
        return
    for trace, verdict in [
        (t.metadata["rationale"], "Yes"),
        (t.metadata["rejected"], "No"),
    ]:
        yield f"{t.prompt}\n{trace}\nIs the last step correct?", verdict


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"process-supervision": {}}
    return run(
        train,
        runs=runs,
        name="process-supervision",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
