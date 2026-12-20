"""Does the same teacher suit every base model?"""

from dataclasses import replace

from grad.training import answer_scores, chat, supervise


def train(trainer, tasks, *, steps=4, enabled=True):
    pool = [t.metadata["candidates"][:3] for t in tasks]
    if any(len(row) != 3 for row in pool):
        raise ValueError("Provide three teacher replies per request")
    scores = []
    for start in range(0, len(tasks), 4):
        chats = [
            chat(t.prompt, a)
            for t, row in zip(
                tasks[start : start + 4], pool[start : start + 4], strict=True
            )
            for a, _ in row
        ]
        scores.extend(answer_scores(trainer, chats))
    likelihoods = [scores[i : i + 3] for i in range(0, len(scores), 3)]

    def utility(j):
        return sum(
            row[j][1] + (2 * lp[j] if enabled else 0)
            for row, lp in zip(pool, likelihoods, strict=True)
        )

    teacher = max(range(3), key=utility)
    selected = []
    for t, row, lp in zip(tasks, pool, likelihoods, strict=True):
        idx = teacher
        selected.append(replace(t, expected_output=row[idx][0]))
    supervise(trainer, selected, steps, lambda t: [(t.prompt, t.expected_output)])


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"reward": variants["reward"], "compatible": variants["compatible"]}
    return run(
        train,
        runs=runs,
        name="teacher-compatibility",
        model="qwen/qwen3.5-2b",
        dataset="ranked-answers",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
