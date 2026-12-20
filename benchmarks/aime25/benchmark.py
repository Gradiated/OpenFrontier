"""Evaluate every model on the same tasks. Report the mean reward per model."""

source = {
    "repo": "MathArena/aime_2025",
    "config": "default",
    "split": "train",
    "revision": "c94da77eb22bbd6439e62a323bec18493a421302",
    "score": "aime25_answer",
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
        name="aime25",
        dataset="aime25",
        dataset_version=1,
        env=env,
        samples=1,
        temperature=0.0,
        max_tokens=4096,
        thinking="off",
    )


if __name__ == "__main__":
    from evaluate import run

    run(benchmark, source=source, max_cost_usd=2.0)
