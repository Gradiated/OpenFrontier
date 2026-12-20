"""How does an agent learn the boundary between a question and a tool argument?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, a
        return
    import json

    yield (
        "Available: search(query: str)\n" + q,
        json.dumps({"name": "search", "arguments": {"query": m["query"]}}),
    )
    yield q + "\nResult: " + m["document"], a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"direct": variants["direct"], "tool-use": variants["tool-use"]}
    return run(
        train,
        runs=runs,
        name="seal-tools",
        model="qwen/qwen3.5-2b",
        dataset="search",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
