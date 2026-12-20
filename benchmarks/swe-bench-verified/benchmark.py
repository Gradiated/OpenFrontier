"""Evaluate every model on the same tasks. Report the mean reward per model."""

from pathlib import Path


def benchmark():
    import grad
    from evaluate import fingerprint

    folder = Path(__file__).parent / "tasks"
    if not folder.is_dir():
        raise ValueError(
            f"Prepare the held-out tasks first. See {folder.parent}/README.md"
        )
    tasks = grad.load_harbor(folder)
    env = grad.HarborEnvironment(
        tasks,
        tools="bash",
        max_turns=30,
        version=fingerprint(__file__),
    )
    # Only public instructions are uploaded. The verifier stays with the task.
    return grad.Benchmark(
        name="swe-bench-verified",
        tasks=[grad.Task(id=t.name, prompt=t.instruction) for t in tasks],
        env=env,
        max_turns=30,
        samples=1,
        temperature=0.0,
        max_tokens=1024,
        thinking="off",
    )


if __name__ == "__main__":
    from evaluate import run

    run(benchmark, source=None, max_cost_usd=2.0)
