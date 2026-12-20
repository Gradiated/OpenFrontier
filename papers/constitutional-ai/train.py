from grad.training import DEFAULT_SAMPLING, synthesize


def build(tasks, ask):
    principle = "Be honest about uncertainty. Remove unsupported claims and keep the answer useful."
    questions = [t.prompt for t in tasks]
    drafts = ask(questions, 0)
    critiques = ask(
        [
            f"Question: {q}\nDraft: {d}\nCritique the draft using this principle: {principle}"
            for q, d in zip(questions, drafts)
        ],
        1,
    )
    revisions = ask(
        [
            f"{q}\nDraft: {d}\nCritique: {c}\nReturn only the corrected answer."
            for q, d, c in zip(questions, drafts, critiques)
        ],
        2,
    )
    return zip(questions, revisions, strict=True)


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    synthesize(trainer, tasks, steps, sampling, build)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"constitutional-ai": {}}
    return run(
        train,
        runs=runs,
        name="constitutional-ai",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
