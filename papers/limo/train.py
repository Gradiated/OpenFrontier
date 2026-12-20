from grad.training import supervise


def examples(t):
    yield t.prompt, t.metadata["rationale"] + " \\boxed{" + t.expected_output + "}"


def train(trainer, tasks, *, steps=4):
    # Keep the most detailed available solutions as a small curation ablation.
    tasks = sorted(tasks, key=lambda t: len(t.metadata["rationale"]), reverse=True)[:8]
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"limo": {}}
    return run(
        train,
        runs=runs,
        name="limo",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
