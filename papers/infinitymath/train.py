"""Can one worked example teach a whole family of calculations?"""

from grad.training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    import re

    x, y, z = map(int, re.findall(r"\d+", q))
    for n in (x, x + 30, x + 60):
        yield (
            f"Compute the remainder for {n} boxes of {y} after selling {z}.",
            f"def left(boxes, size, sold): return boxes * size - sold\nleft({n}, {y}, {z}) = {n * y - z}",
        )


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"worked": variants["worked"], "parameterized": variants["parameterized"]}
    return run(
        train,
        runs=runs,
        name="infinitymath",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
