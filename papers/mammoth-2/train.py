"""How much cleanup does an extracted question need?"""

from training import DEFAULT_SAMPLING, synthesize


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


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
