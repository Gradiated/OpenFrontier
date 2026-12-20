import grad

from grad.training import DEFAULT_SAMPLING, distill


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING, teacher):
    method = grad.OnPolicyDistiller(trainer, teacher, mode="jsd")
    distill(trainer, tasks, steps, sampling, method)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"gkd": {}}
    return run(
        train,
        runs=runs,
        name="gkd",
        model="qwen/qwen3.5-2b",
        teacher="qwen/qwen3.5-4b",
        dataset="math-reasoning",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
