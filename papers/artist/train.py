"""Can a calculator call learn from the final answer alone?"""

from dataclasses import replace

from grad.training import DEFAULT_SAMPLING, group_ppo, rl


def last_turn(trajectory):
    """Keep earlier context visible but train only on the final answer."""
    if trajectory.failed or not trajectory.segments:
        return trajectory
    segment = trajectory.segments[-1]
    final = max(segment.turn_ids)
    weights = [
        w if turn == final else 0.0
        for w, turn in zip(segment.weights, segment.turn_ids, strict=True)
    ]
    return replace(trajectory, segments=[replace(segment, weights=weights)])


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        if not enabled:
            groups = [[last_turn(t) for t in group] for group in groups]
        return group_ppo(groups)

    rl(trainer, env, tasks, steps, sampling, objective)


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"last": variants["last"], "all-turns": variants["all-turns"]}
    return run(
        train,
        runs=runs,
        name="artist",
        model="qwen/qwen3.5-2b",
        dataset="arithmetic-tool",
        environment="arithmetic-tool",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
