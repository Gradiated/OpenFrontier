import torch.nn.functional as F

from grad.training import PairLoss, chat, task_batch, update


def loss(total, mean, ratios):
    return -F.logsigmoid(0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4):
    for i in range(steps):
        pairs = []
        for t in task_batch(tasks, i):
            other = next(x for x in tasks if x.expected_output != t.expected_output)
            prompt = (
                t.prompt
                + "\nSource: "
                + t.metadata["document"]
                + "\nDraft a sourced answer."
            )
            for author in (t.expected_output, other.expected_output):
                pairs.append(chat(prompt, author + " [1]. " + t.metadata["document"]))
        update(trainer, pairs, PairLoss(loss, True), "dpo")


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"webthinker": {}}
    return run(
        train,
        runs=runs,
        name="webthinker",
        model="qwen/qwen3.5-2b",
        dataset="search",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
