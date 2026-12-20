import grad

from grad.training import DEFAULT_SAMPLING, distill


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    hints = {task.prompt: task.metadata["hint"] for task in tasks}
    # Only the frozen teacher sees the hint. The student sees the bare question.
    method = grad.SelfDistiller(
        trainer, hint_fn=hints.__getitem__, teacher_weights="initial", mode="reverse_kl"
    )
    distill(trainer, tasks, steps, sampling, method)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"sdft": {}}
    return run(
        train,
        runs=runs,
        name="sdft",
        model="qwen/qwen3.5-2b",
        dataset="math-reasoning",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
