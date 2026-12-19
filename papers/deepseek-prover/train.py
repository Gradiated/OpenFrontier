"""Can one proof supply a second theorem to practice?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["lemma"] + "\n  " + a
        return
    yield q, m["lemma"] + "\n  " + a
    claim, proof = m["lemma"].split(" := ")
    context = q.rsplit(" : ", 1)[0]
    yield context + " : " + claim.split(" : ", 1)[1] + " := by", "exact " + proof


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
