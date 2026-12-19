"""Can one worked example teach a whole family of calculations?"""

from training import supervise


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


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
