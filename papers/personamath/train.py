"""Can the same reasoning be taught through different roles?"""

from grad.training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    yield "As a stock clerk: " + q, "Stock balance: " + m["rationale"]
    yield (
        "As a tutor: " + q,
        m["hint"] + " " + m["rationale"] + " Check the sign of the sale.",
    )


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"worked": variants["worked"], "roles": variants["roles"]}
    return run(
        train,
        runs=runs,
        name="personamath",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
