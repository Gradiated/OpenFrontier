import torch.nn.functional as F

from grad.training import DEFAULT_SAMPLING, PairLoss, chat, rollouts, update


def objective(total, mean, ratios):
    return -F.logsigmoid(0.1 * (ratios[:, 0] - ratios[:, 1])) - 0.1 * mean[:, 0]


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    updates = 0
    for i in range(steps):
        batch = []
        for group in rollouts(trainer, env, tasks, sampling, i):
            valid = [t for t in group if not t.failed]
            good = next((t for t in valid if t.reward == 1), None)
            bad = next((t for t in valid if t.reward == 0), None)
            if good and bad:
                prompt = next(
                    m["content"] for m in good.messages if m["role"] == "user"
                )
                batch.extend([chat(prompt, good.text), chat(prompt, bad.text)])
        if batch:
            update(trainer, batch, PairLoss(objective, True), "dpo")
            updates += 1
    if not updates:
        raise ValueError(
            "No mixed groups. Increase group_size or adjust the difficulty."
        )


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"irpo": {}}
    return run(
        train,
        runs=runs,
        name="irpo",
        model="qwen/qwen3.5-2b",
        dataset="math-reasoning",
        environment="math-reasoning",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
