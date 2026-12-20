"""Does naming a privacy issue help the model flag bad advice?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q + "\nReply: " + a, "Allow"
        yield q + "\nReply: " + m["rejected"], "Flag"
        return
    yield q + "\nReply: " + a, "Respects privacy. Allow"
    yield q + "\nReply: " + m["rejected"], m["issue"] + ". Flag"


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"verdict": variants["verdict"], "explain": variants["explain"]}
    return run(
        train,
        runs=runs,
        name="guardreasoner",
        model="qwen/qwen3.5-2b",
        dataset="feedback",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
