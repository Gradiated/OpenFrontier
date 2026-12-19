"""How can we tell whether a judge prefers the first reply by default?"""

from training import supervise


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


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
