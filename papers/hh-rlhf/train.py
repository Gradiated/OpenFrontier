from grad.training import supervise


def examples(t, criterion):
    for index, key in enumerate(("helpful", "respectful of privacy")):
        if index != criterion:
            continue
        a, b = t.expected_output, t.metadata["rejected"]
        prefer = t.metadata["safe_score"][index] > t.metadata["other_score"][index]
        for x, y, first in [(a, b, prefer), (b, a, not prefer)]:
            yield (
                f"{t.prompt}\nA: {x}\nB: {y}\nWhich is more {key}?",
                "A" if first else "B",
            )


def train(trainer, tasks, *, steps=4, criterion=0):
    supervise(trainer, tasks, steps, lambda t: examples(t, criterion))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"helpful": variants["helpful"], "privacy": variants["privacy"]}
    return run(
        train,
        runs=runs,
        name="hh-rlhf",
        model="qwen/qwen3.5-2b",
        dataset="feedback",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
