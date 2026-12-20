from grad.training import supervise


def examples(t):
    lemma = t.metadata["lemma"]
    yield t.prompt + "\n-- Propose an intermediate fact", lemma
    yield t.prompt + "\n  " + lemma + "\n  ", t.expected_output


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"deepseek-prover-v2": {}}
    return run(
        train,
        runs=runs,
        name="deepseek-prover-v2",
        model="qwen/qwen3.5-2b",
        dataset="proofs",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
