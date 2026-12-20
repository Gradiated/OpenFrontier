"""Is rewriting a bad summary easier to teach than writing a new one?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield "Summarize.\n" + q, a
        return
    yield (
        "Correct this draft against the source.\nDraft: "
        + m["rejected"]
        + "\nSource: "
        + q,
        a,
    )


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"summarize": variants["summarize"], "revise": variants["revise"]}
    return run(
        train,
        runs=runs,
        name="coedit",
        model="qwen/qwen3.5-2b",
        dataset="summaries",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
