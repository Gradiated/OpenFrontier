"""Can a prover finish a proof from a useful prefix?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["lemma"] + "\n  " + a
        return
    yield q + "\n  " + m["lemma"], a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"complete": variants["complete"], "resume": variants["resume"]}
    return run(
        train,
        runs=runs,
        name="deepseek-prover-v15",
        model="qwen/qwen3.5-2b",
        dataset="proofs",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
