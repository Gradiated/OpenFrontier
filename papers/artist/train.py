"""Can a calculator call learn from the final answer alone?"""

from dataclasses import replace

from training import DEFAULT_SAMPLING, group_ppo, rl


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


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
