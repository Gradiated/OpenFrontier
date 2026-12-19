"""Imitate complete repair trajectories or restrict training to accepted fixes."""

import grad
from training import demonstrations, task_batch, tool_chat, update

OFFLINE_TRACES = True


def select(env, tasks, *, successful_only, last_only):
    for task, trace in demonstrations(env, tasks):
        if successful_only and not trace["passed"]:
            continue
        if "messages" in trace:
            # Original OpenHands transcripts already include their tool protocol.
            yield {
                "messages": trace["messages"],
                "train_on": "last" if last_only else "all_assistant",
            }
        else:
            yield tool_chat(env, task, trace, last_only=last_only)


def train(trainer, tasks, *, env, steps=4, successful_only=True, last_only=False):
    examples = list(
        select(env, tasks, successful_only=successful_only, last_only=last_only)
    )
    if not examples:
        raise ValueError("No verified repairs. Include a passing trace.")
    for step in range(steps):
        update(trainer, task_batch(examples, step), grad.losses.CrossEntropy())


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
