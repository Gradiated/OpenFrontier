"""Evaluate every model on the same tasks. Report the mean reward per model."""

source = {
    "repo": "TIGER-Lab/MMLU-Pro",
    "config": "default",
    "split": "test",
    "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
    "score": "mmlu_pro_answer",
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
        name="mmlu_pro",
        dataset="mmlu_pro",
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
