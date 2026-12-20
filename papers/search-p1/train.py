"""Can an unsuccessful search still make a useful first move?"""

from grad.training import DEFAULT_SAMPLING, centered, group_ppo, rl


def credit(group, budget):
    rewards = [t.reward for t in group]
    values = []
    for t, r in zip(group, rewards):
        query = next((m["content"] for m in t.messages if m["role"] == "assistant"), "")
        words = set(query.lower().split()) - {"search"}
        prompt = next(m["content"] for m in t.messages if m["role"] == "user")
        gold = set(prompt.lower().rstrip("?").split()) - {"who", "the"}
        values.append(r + 0.25 * len(words & gold) / max(1, len(gold)))
    return centered(values)


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        if not enabled:
            return group_ppo(groups)
        return group_ppo(groups, lambda group: credit(group, sampling.max_tokens))

    rl(trainer, env, tasks, steps, sampling, objective)


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"centered": variants["centered"], "path": variants["path"]}
    return run(
        train,
        runs=runs,
        name="search-p1",
        model="qwen/qwen3.5-2b",
        dataset="search",
        environment="search",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
