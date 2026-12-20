"""Evaluate every model on the same tasks. Report the mean reward per model."""

source = {
    "repo": "openai/gsm8k",
    "config": "main",
    "split": "test",
    "revision": "740312add88f781978c0658806c59bc2815b9866",
    "score": "gsm8k_answer",
    "validator": "final_number",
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
        name="gsm8k",
        dataset="gsm8k",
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
