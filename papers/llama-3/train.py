"""Does a judge pick better targets than a random draw?"""

from grad.training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        import random

        yield q, random.Random(t.id).choice(m["candidates"])[0]
        return
    yield q, max(m["candidates"], key=lambda pair: pair[1])[0]


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"random": variants["random"], "best": variants["best"]}
    return run(
        train,
        runs=runs,
        name="llama-3",
        model="qwen/qwen3.5-2b",
        dataset="ranked-answers",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
