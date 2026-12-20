"""Does the order of short and long examples matter?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    yield q, m["rationale"] if m.get("late") else a


def train(trainer, tasks, *, steps=4, enabled=True):
    from dataclasses import replace

    if enabled:
        tasks = [
            replace(t, metadata={**t.metadata, "late": i >= len(tasks) // 2})
            for i, t in enumerate(tasks)
        ]
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"worked": variants["worked"], "curriculum": variants["curriculum"]}
    return run(
        train,
        runs=runs,
        name="light-r1",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
