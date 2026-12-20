"""Can a short description of a task generate a useful new request?"""

from grad.training import DEFAULT_SAMPLING, synthesize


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


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"original": variants["original"], "decode": variants["decode"]}
    return run(
        train,
        runs=runs,
        name="codeclm",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
