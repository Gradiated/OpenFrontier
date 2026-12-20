"""Can explaining relevance teach a ranker which passage to read?"""

from grad.training import supervise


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


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"label": variants["label"], "justify": variants["justify"]}
    return run(
        train,
        runs=runs,
        name="reasonrank",
        model="qwen/qwen3.5-2b",
        dataset="search",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
