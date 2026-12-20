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


if __name__ == "__main__":
    from runtime import run

    run(train)
