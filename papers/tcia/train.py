"""Can you change the constraints while preserving the task?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, _m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, a
        return
    import json

    yield (
        q + "\nWrap the answer in a JSON object with key result.",
        json.dumps({"result": a}),
    )
    yield q + "\nPrefix the answer with Result.", "Result " + a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"direct": variants["direct"], "crossed": variants["crossed"]}
    return run(
        train,
        runs=runs,
        name="tcia",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
