"""Can a short description of a task generate a useful new request?"""

from training import DEFAULT_SAMPLING, synthesize


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def build(batch, ask):
        codes = [t.metadata["category"] + " / reply with one word" for t in batch]
        queries = (
            ask(
                [
                    "Write one request for this skill and constraint: " + code
                    for code in codes
                ],
                0,
            )
            if enabled
            else [t.prompt for t in batch]
        )
        yield from zip(queries, ask(queries, 1), strict=True)

    synthesize(trainer, tasks, steps, sampling, build)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
