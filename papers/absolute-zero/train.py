import grad

if __package__:
    from .training import (
        DEFAULT_SAMPLING,
        IncompleteGeneration,
        chat,
        generate,
        task_batch,
        update,
    )
else:
    from training import (
        DEFAULT_SAMPLING,
        IncompleteGeneration,
        chat,
        generate,
        task_batch,
        update,
    )


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    seeds = [t.metadata["expression"] for t in tasks]
    updates = 0
    for i in range(steps):
        prompts = [
            "Change one number in " + s + ". Output only an expression like 5 + 2."
            for s in task_batch(seeds, i)
        ]
        try:
            proposals = generate(trainer, prompts, sampling, sampling.seed + i)
        except IncompleteGeneration:
            continue
        data = []
        for expr in proposals:
            result = env.calculate(expr)
            if result.lstrip("-").isdigit():
                seeds.append(expr)
                data.append(chat("Compute " + expr, result))
        if not data:
            continue
        update(trainer, data, grad.losses.CrossEntropy())
        updates += 1
    if not updates:
        raise ValueError(
            "No complete examples. Check sampling and increase the token budget."
        )


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
