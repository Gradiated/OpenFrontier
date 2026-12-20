"""Can a quality tag make imperfect answers useful?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, a
        yield q, a
        yield q, m["rejected"]
        return
    yield "Expert: " + q, a
    yield "Expert: " + q, a
    yield "Regular: " + q, m["rejected"]


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"mixed": variants["mixed"], "conditioned": variants["conditioned"]}
    return run(
        train,
        runs=runs,
        name="openchat",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
