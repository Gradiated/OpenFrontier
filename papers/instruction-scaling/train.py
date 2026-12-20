"""How much does increasing the number of distinct requests help?"""

from grad.training import supervise


def train(trainer, tasks, *, steps=4, enabled=True):
    if enabled:
        tasks = tasks[: max(1, len(tasks) // 4)]
    supervise(trainer, tasks, steps, lambda t: [(t.prompt, t.expected_output)])


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"full": variants["full"], "quarter": variants["quarter"]}
    return run(
        train,
        runs=runs,
        name="instruction-scaling",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
