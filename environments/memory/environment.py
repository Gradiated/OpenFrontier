"""Stateful tasks for the Grad Python SDK."""

from grad import Environment, Observation


class Notebook(Environment):
    max_turns = 2
    system_prompt = (
        "First write a brief updated memory. Then answer the question in one word."
    )

    def setup(self, task, rollout_id):
        return {"question": task.metadata["question"]}

    def step(self, handle, action):
        if "note" in handle:
            return Observation(done=True)
        handle["note"] = action.text
        return Observation(
            text=action.text + "\n" + handle["question"]
        )

    def evaluate(self, handle, trajectory):
        answer = trajectory.expected_output.casefold()
        return float(
            answer in handle["note"].casefold()
            and answer == trajectory.text.strip().rstrip(".").casefold()
        )


def build(tasks):
    return Notebook(tasks=tasks, version="memory-v1")
