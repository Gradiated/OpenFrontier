"""How does the sampling distribution change exposure to different languages?"""

from grad.training import supervise


def select(tasks, enabled):
    from collections import defaultdict

    groups = defaultdict(list)
    for t in tasks:
        groups[t.metadata["language"]].append(t)
    size = max(map(len, groups.values()))
    balanced = [group[i % len(group)] for i in range(size) for group in groups.values()]
    if enabled:
        return balanced
    english = groups["en"]
    if not english:
        raise ValueError("The control needs English examples")
    return [english[i % len(english)] if i % 2 else t for i, t in enumerate(balanced)]


def train(trainer, tasks, *, steps=4, enabled=True):
    rows = select(tasks, enabled)
    supervise(trainer, rows, steps, lambda t: [(t.prompt, t.expected_output)])


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"english-heavy": variants["english-heavy"], "balanced": variants["balanced"]}
    return run(
        train,
        runs=runs,
        name="qwen",
        model="qwen/qwen3.5-2b",
        dataset="multilingual",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
