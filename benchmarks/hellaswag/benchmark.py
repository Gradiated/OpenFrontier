"""Evaluate every model on the same tasks. Report the mean reward per model."""

source = {
    "repo": "Rowan/hellaswag",
    "config": "default",
    "split": "validation",
    "revision": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
    "score": "hellaswag_answer",
    "validator": "choice",
}


def score(trajectory):
    from grading import GRADERS

    grade = GRADERS[source["validator"]]
    return float(grade(trajectory.text, trajectory.expected_output))


def benchmark():
    import grad
    from evaluate import fingerprint

    env = grad.Environment(
        max_turns=1,
        rubric=grad.Rubric([grad.Scorer(source["score"], fn=score)]),
        version=fingerprint(__file__),
    )
    return grad.Benchmark(
        name="hellaswag",
        dataset="hellaswag",
        dataset_version=1,
        env=env,
        samples=1,
        temperature=0.0,
        max_tokens=64,
        thinking="off",
    )


if __name__ == "__main__":
    from evaluate import run

    run(benchmark, source=source, max_cost_usd=2.0)
