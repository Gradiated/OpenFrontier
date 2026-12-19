"""Can a syllabus produce more varied questions than a single example?"""

from training import DEFAULT_SAMPLING, synthesize


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def build(batch, ask):
        prompts = [
            "Design one exercise in " + t.metadata["category"]
            if enabled
            else "Write another exercise like this one. " + t.prompt
            for t in batch
        ]
        queries = ask(prompts, 0)
        yield from zip(queries, ask(queries, 1), strict=True)

    synthesize(trainer, tasks, steps, sampling, build)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
