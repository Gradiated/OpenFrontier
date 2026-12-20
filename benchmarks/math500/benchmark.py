"""Evaluate every model on the same tasks. Report the mean reward per model."""

source = {
    "repo": "HuggingFaceH4/MATH-500",
    "config": "default",
    "split": "test",
    "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    "score": "math500_answer",
    "validator": "math_equivalence",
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
        name="math500",
        dataset="math500",
        dataset_version=1,
        env=env,
        samples=1,
        temperature=0.0,
        max_tokens=1024,
        thinking="off",
    )


if __name__ == "__main__":
    from evaluate import run

    run(benchmark, source=source, max_cost_usd=2.0)
