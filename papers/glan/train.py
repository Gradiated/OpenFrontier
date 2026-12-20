"""Can a syllabus produce more varied questions than a single example?"""

from grad.training import DEFAULT_SAMPLING, synthesize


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


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"example": variants["example"], "taxonomy": variants["taxonomy"]}
    return run(
        train,
        runs=runs,
        name="glan",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
