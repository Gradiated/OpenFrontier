import torch.nn.functional as F

from grad.training import PairLoss, chat, task_batch, update


def ranking_loss(total, mean, ratios):
    return -F.logsigmoid(total[:, 0] - total[:, 1])


def score_prompt(question, answer):
    return f"Question: {question}\nAnswer: {answer}\nWould the user prefer this answer?"


def train(trainer, tasks, *, steps=4):
    for i in range(steps):
        pairs = [
            chat(score_prompt(t.prompt, a), "Yes")
            for t in task_batch(tasks, i)
            for a in (t.expected_output, t.metadata["rejected"])
        ]
        update(trainer, pairs, PairLoss(ranking_loss, False), "dpo")


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"instructgpt": {}}
    return run(
        train,
        runs=runs,
        name="instructgpt",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
