import grad
import torch.nn.functional as F

from grad.training import DEFAULT_SAMPLING, PairLoss, chat, rollouts, task_batch, update


def loss(total, mean, ratios):
    return -F.logsigmoid(0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, preference=False):
    for i in range(steps):
        groups = rollouts(trainer, env, tasks, sampling, i)
        unique = [
            len(set(texts)) / len(texts)
            for g in groups
            if (texts := [t.text for t in g if not t.failed])
        ]
        if not unique:
            raise ValueError("No answers to compare")
        batch = task_batch(tasks, i)
        data = [
            chat(t.prompt, a)
            for t in batch
            for a in (
                [t.expected_output, t.metadata["rejected"]]
                if preference
                else [t.expected_output]
            )
        ]
        update(
            trainer,
            data,
            PairLoss(loss, True) if preference else grad.losses.CrossEntropy(),
            "dpo" if preference else "sft",
            unique=sum(unique) / len(unique),
        )


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"sft": variants["sft"], "dpo": variants["dpo"]}
    return run(
        train,
        runs=runs,
        name="rlhf-diversity",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        environment="preferences",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
