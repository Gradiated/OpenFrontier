import torch.nn.functional as F

from grad.training import (
    DEFAULT_SAMPLING,
    IncompleteGeneration,
    PairLoss,
    answer_scores,
    chat,
    generate,
    task_batch,
    update,
)


def loss(total, mean, ratios):
    return -F.logsigmoid(0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    updates = 0
    for i in range(steps):
        batch = task_batch(tasks, i)
        try:
            drafts = generate(
                trainer, [t.prompt for t in batch], sampling, sampling.seed + i
            )
        except IncompleteGeneration:
            continue
        pairs = []
        for t, draft in zip(batch, drafts, strict=True):
            candidates = [draft, t.expected_output]
            if draft == t.expected_output:
                continue
            verdicts = [
                chat(f"{t.prompt}\nAnswer: {a}\nIs it excellent?", "Yes")
                for a in candidates
            ]
            scores = answer_scores(trainer, verdicts)
            if scores[0] == scores[1]:
                continue
            if scores[0] < scores[1]:
                candidates.reverse()
            pairs.extend(chat(t.prompt, a) for a in candidates)
        if not pairs:
            continue
        update(trainer, pairs, PairLoss(loss, True), "dpo")
        updates += 1
    if not updates:
        raise ValueError(
            "No complete examples. Check sampling and increase the token budget."
        )


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"self-rewarding": {}}
    return run(
        train,
        runs=runs,
        name="self-rewarding",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
