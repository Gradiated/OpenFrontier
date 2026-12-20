"""Evaluate every model on the same tasks. Report the mean reward per model."""

source = {
    "repo": "google/IFEval",
    "config": "default",
    "split": "train",
    "revision": "966cd89545d6b6acfd7638bc708b98261ca58e84",
    "score": "ifeval_instructions",
    "validator": "ifeval",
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
        name="ifeval",
        dataset="ifeval",
        dataset_version=1,
        env=env,
        samples=1,
        temperature=0.0,
        max_tokens=512,
        thinking="off",
    )


if __name__ == "__main__":
    from evaluate import run

    run(benchmark, source=source, max_cost_usd=2.0)
