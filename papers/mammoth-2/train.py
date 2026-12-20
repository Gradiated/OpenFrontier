"""How much cleanup does an extracted question need?"""

from grad.training import DEFAULT_SAMPLING, synthesize


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def build(batch, ask):
        pages = [
            "Home | Archive\nExercise: "
            + t.prompt
            + "\nSolution: "
            + t.metadata["rationale"]
            + "\nLeave a comment"
            for t in batch
        ]
        queries = (
            ask(["Extract only the exercise question.\n" + p for p in pages], 0)
            if enabled
            else pages
        )
        yield from zip(queries, [t.metadata["rationale"] for t in batch], strict=True)

    synthesize(trainer, tasks, steps, sampling, build)


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"raw": variants["raw"], "extract": variants["extract"]}
    return run(
        train,
        runs=runs,
        name="mammoth-2",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
