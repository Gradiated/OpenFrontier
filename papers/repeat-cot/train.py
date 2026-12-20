"""What if the student sees a strong example again immediately?"""

from grad.training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    yield q, m["rationale"]


def train(trainer, tasks, *, steps=4, enabled=True):
    if enabled:
        tasks = [
            t
            for start in range(0, len(tasks), 4)
            for _ in range(2)
            for t in tasks[start : start + 4]
        ]
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"worked": variants["worked"], "repeat": variants["repeat"]}
    return run(
        train,
        runs=runs,
        name="repeat-cot",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
