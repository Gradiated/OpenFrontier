"""What question would make this paragraph a good answer?"""

from grad.training import DEFAULT_SAMPLING, synthesize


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


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"original": variants["original"], "backtranslate": variants["backtranslate"]}
    return run(
        train,
        runs=runs,
        name="instruction-backtranslation",
        model="qwen/qwen3.5-2b",
        dataset="summaries",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
