import grad

from grad.training import DEFAULT_SAMPLING, distill


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    solutions = {
        t.prompt: t.metadata["rationale"] + " Answer: " + t.expected_output
        for t in tasks
    }
    teacher = grad.SelfDistiller(
        trainer,
        hint_fn=solutions.__getitem__,
        teacher_weights="initial",
        mode="reverse_kl",
    )
    distill(trainer, tasks, steps, sampling, teacher)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"self-distilled-reasoner": {}}
    return run(
        train,
        runs=runs,
        name="self-distilled-reasoner",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
