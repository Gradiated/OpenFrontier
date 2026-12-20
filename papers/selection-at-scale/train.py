"""Does filtering help as you increase the fraction you keep?"""

from grad.training import supervise


def select(tasks, enabled):
    import random

    fraction = 0.5
    k = max(1, round(len(tasks) * fraction))
    if enabled:
        return sorted(tasks, key=lambda t: t.metadata["score"], reverse=True)[:k]
    return random.Random(11).sample(tasks, k)


def train(trainer, tasks, *, steps=4, enabled=True):
    rows = select(tasks, enabled)
    supervise(trainer, rows, steps, lambda t: [(t.prompt, t.expected_output)])


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"random": variants["random"], "quality": variants["quality"]}
    return run(
        train,
        runs=runs,
        name="selection-at-scale",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
