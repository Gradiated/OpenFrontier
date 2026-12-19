"""What question would make this paragraph a good answer?"""

from training import DEFAULT_SAMPLING, synthesize


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def build(batch, ask):
        texts = [t.expected_output for t in batch]
        prompts = (
            ask(
                [
                    "Write just the request that could have elicited this reply. " + a
                    for a in texts
                ],
                0,
            )
            if enabled
            else [t.prompt for t in batch]
        )
        yield from zip(prompts, texts, strict=True)

    synthesize(trainer, tasks, steps, sampling, build)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
