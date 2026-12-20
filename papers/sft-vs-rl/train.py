import grad

from grad.training import DEFAULT_SAMPLING, normalized_ppo, rl, supervise


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    return batch, normalized_ppo(batch) if batch else None


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING, supervised=False):
    if supervised:
        supervise(
            trainer,
            tasks,
            steps,
            lambda t: [
                (
                    t.prompt,
                    t.metadata["rationale"] + " \\boxed{" + t.expected_output + "}",
                )
            ],
        )
    else:
        rl(trainer, env, tasks, steps, sampling, objective)


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"sft": variants["sft"], "grpo": variants["grpo"]}
    return run(
        train,
        runs=runs,
        name="sft-vs-rl",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        environment="worked-math",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
