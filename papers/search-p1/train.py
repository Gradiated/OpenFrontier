"""Can an unsuccessful search still make a useful first move?"""

from training import DEFAULT_SAMPLING, centered, group_ppo, rl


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


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
