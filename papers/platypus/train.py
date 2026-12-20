"""What does a near-duplicate cost under a fixed data budget?"""

from grad.training import supervise


def select(tasks, enabled):
    from dataclasses import replace

    pool = [item for t in tasks for item in (t, replace(t, prompt=t.prompt + "!"))]
    if not enabled:
        return pool[:8]
    unique = {}
    for t in pool:
        unique.setdefault(t.prompt.lower().rstrip(".!? "), t)
    return list(unique.values())[:8]


def train(trainer, tasks, *, steps=4, enabled=True):
    rows = select(tasks, enabled)
    supervise(trainer, rows, steps, lambda t: [(t.prompt, t.expected_output)])


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"unfiltered": variants["unfiltered"], "deduplicate": variants["deduplicate"]}
    return run(
        train,
        runs=runs,
        name="platypus",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
