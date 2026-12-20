import grad

from grad.training import DEFAULT_SAMPLING, answer_scores, chat, task_batch, update


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    for i in range(steps):
        batch = task_batch(tasks, i)
        prompts = [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": t.prompt + " Think of a useful intermediate step.",
                    }
                ]
            }
            for t in batch
        ]
        samples = (
            trainer.sample(
                prompts,
                max_tokens=sampling.max_tokens,
                temperature=1.0,
                thinking="off",
                seed=sampling.seed + i,
            )
            .result()
            .results
        )
        data = []
        for t, result in zip(batch, samples, strict=True):
            thought = result.samples[0]
            if thought.finish_reason == "length":
                continue
            base, extra = answer_scores(
                trainer,
                [
                    chat(t.prompt, t.expected_output),
                    chat(t.prompt + " Thought: " + thought.text, t.expected_output),
                ],
            )
            if extra != base:
                data.append(
                    grad.Datum.from_sample(
                        result.prompt_tokens, thought, advantage=extra - base
                    )
                )
        update(trainer, data, grad.losses.ImportanceSampling(), "rl")


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"quiet-star": {}}
    return run(
        train,
        runs=runs,
        name="quiet-star",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
