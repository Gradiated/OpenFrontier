import grad

from grad.training import DEFAULT_SAMPLING, distill


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    hints = {task.prompt: task.metadata["hint"] for task in tasks}
    # Only the frozen teacher sees the hint. The student sees the bare question.
    method = grad.SelfDistiller(
        trainer, hint_fn=hints.__getitem__, teacher_weights="initial", mode="reverse_kl"
    )
    distill(trainer, tasks, steps, sampling, method)


if __name__ == "__main__":
    from runtime import run

    run(train)
