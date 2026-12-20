import grad

from grad.training import DEFAULT_SAMPLING, distill


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING, teacher):
    method = grad.OnPolicyDistiller(trainer, teacher, mode="jsd")
    distill(trainer, tasks, steps, sampling, method)


if __name__ == "__main__":
    from runtime import run

    run(train)
