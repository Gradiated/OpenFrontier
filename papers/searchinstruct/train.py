"""Can a small domain collection supply its own retrieval instructions?"""

from grad.training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["query"]
        return
    yield "Ask a question answered by this passage.\n" + m["document"], q
    yield q, m["query"]


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"lookup": variants["lookup"], "generate": variants["generate"]}
    return run(
        train,
        runs=runs,
        name="searchinstruct",
        model="qwen/qwen3.5-2b",
        dataset="search",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
