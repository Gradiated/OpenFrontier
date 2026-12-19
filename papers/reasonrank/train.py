"""Can explaining relevance teach a ranker which passage to read?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    docs = [m["document"], m["distractor"]]
    if int(t.id) % 2:
        docs.reverse()
    label = "AB"[docs.index(m["document"])]
    prompt = f"{q}\nA. {docs[0]}\nB. {docs[1]}"
    if not enabled:
        yield prompt, label
        return
    yield prompt, f"The passage about {m['query']} identifies {a}. Pick {label}."


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
