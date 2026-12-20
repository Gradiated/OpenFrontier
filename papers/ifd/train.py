from grad.trainers import _values

from grad.training import chat, supervise


def difficulty(trainer, t):
    # log IFD = conditioned NLL minus answer-only NLL.
    pairs = [chat(t.prompt, t.expected_output), chat("", t.expected_output)]
    batch = trainer.render(pairs).result().data
    scores = trainer.forward(batch, weights="initial").result().logprobs

    def nll(d, lp):
        weights = _values(d.weights)
        return -sum(w * x for w, x in zip(weights, _values(lp))) / sum(weights)

    return nll(batch[0], scores[0]) - nll(batch[1], scores[1])


def train(trainer, tasks, *, steps=4):
    scored = [(difficulty(trainer, t), t) for t in tasks]
    ranked = sorted((p for p in scored if p[0] <= 0), key=lambda p: -p[0])
    selected = [t for _, t in ranked[: max(1, len(tasks) // 2)]]
    supervise(trainer, selected, steps, lambda t: [(t.prompt, t.expected_output)])


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"ifd": {}}
    return run(
        train,
        runs=runs,
        name="ifd",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
