"""How can we tell whether a judge prefers the first reply by default?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        for left, right, pick in [(a, m["rejected"], "A"), (m["rejected"], a, "B")]:
            yield q + "\nA. " + left + "\nB. " + right, pick
        return
    for left, right, pick in [(a, m["rejected"], "A"), (m["rejected"], a, "B")]:
        yield (
            q + "\nA. " + left + "\nB. " + right,
            f"{m['issue']} in {right if pick == 'A' else left} Prefer {pick}.",
        )


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"choice": variants["choice"], "explain": variants["explain"]}
    return run(
        train,
        runs=runs,
        name="rm-r1",
        model="qwen/qwen3.5-2b",
        dataset="feedback",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
