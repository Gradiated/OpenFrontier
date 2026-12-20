"""Evaluate every model on the same tasks. Report the mean reward per model."""

source = {
    "repo": "allenai/openbookqa",
    "config": "main",
    "split": "test",
    "revision": "388097ea7776314e93a529163e0fea805b8a6454",
    "score": "openbookqa_answer",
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
        name="openbookqa",
        dataset="openbookqa",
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
