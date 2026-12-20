from grad.training import answer_scores, chat, supervise


def gain(trainer, env, t):
    call = " [calc(" + t.metadata["expression"] + ")"
    result = env.calculate(t.metadata["expression"])
    prompts = [
        t.prompt + suffix for suffix in ("", call + "]", call + " -> " + result + "]")
    ]
    plain, empty, full = answer_scores(
        trainer, [chat(q, t.expected_output) for q in prompts]
    )
    return full - max(plain, empty)


def train(trainer, tasks, *, env, steps=4, threshold=0.0):
    selected = [t for t in tasks if gain(trainer, env, t) >= threshold]

    def examples(t):
        expr = t.metadata["expression"]
        yield t.prompt, f"[calc({expr}) -> {env.calculate(expr)}] {t.expected_output}"

    supervise(trainer, selected, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"toolformer": {}}
    return run(
        train,
        runs=runs,
        name="toolformer",
        model="qwen/qwen3.5-2b",
        dataset="arithmetic-tool",
        environment="arithmetic-tool",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
