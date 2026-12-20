"""Evaluate every model on the same tasks. Report the mean reward per model."""

source = {
    "repo": "allenai/ai2_arc",
    "config": "ARC-Challenge",
    "split": "test",
    "revision": "210d026faf9955653af8916fad021475a3f00453",
    "score": "arc_answer",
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
        name="arc_challenge",
        dataset="arc_challenge",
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
