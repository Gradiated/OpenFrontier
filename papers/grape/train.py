"""What if the student picks which teacher answer to imitate?"""

from dataclasses import replace

from training import answer_scores, chat, supervise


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
    selected = []
    for t, row, lp in zip(tasks, pool, likelihoods, strict=True):
        idx = (
            max(range(len(row)), key=lp.__getitem__)
            if enabled
            else max(range(len(row)), key=lambda j: row[j][1])
        )
        selected.append(replace(t, expected_output=row[idx][0]))
    supervise(trainer, selected, steps, lambda t: [(t.prompt, t.expected_output)])


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
