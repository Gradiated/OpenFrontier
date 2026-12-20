"""How many top-scoring examples ask for the same skill?"""

from grad.training import supervise


def select(tasks, enabled):
    ranked = sorted(
        tasks, key=lambda t: t.metadata["score"] * len(t.prompt.split()), reverse=True
    )
    if not enabled:
        return ranked[:8]
    skills = {}
    for t in ranked:
        skills.setdefault(t.metadata["category"], t)
    return list(skills.values())[:8]


def train(trainer, tasks, *, steps=4, enabled=True):
    rows = select(tasks, enabled)
    supervise(trainer, rows, steps, lambda t: [(t.prompt, t.expected_output)])


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"top": variants["top"], "diverse": variants["diverse"]}
    return run(
        train,
        runs=runs,
        name="deita",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
