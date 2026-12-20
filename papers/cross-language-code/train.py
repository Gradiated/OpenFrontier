"""Can examples in another language help a Python model?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield "Python: " + q, a
        return
    if int(t.id) % 2:
        yield "JavaScript: " + q, m["javascript"]
    else:
        yield "Python: " + q, a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"python": variants["python"], "bilingual": variants["bilingual"]}
    return run(
        train,
        runs=runs,
        name="cross-language-code",
        model="qwen/qwen3.5-2b",
        dataset="code-edits",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
