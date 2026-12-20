"""Stateful tasks for the Grad Python SDK."""

from grad import Environment, Observation


class LineWorld(Environment):
    max_turns = 3
    system_prompt = "Reply with one move per turn, left or right."

    def setup(self, task, rollout_id):
        return {"position": 0, "goal": task.metadata["goal"]}

    def step(self, handle, action):
        move = action.text.strip().casefold()
        handle["position"] += {"left": -1, "right": 1}.get(move, 0)
        return Observation(
            text=f"Now at {handle['position']}.",
            done=handle["position"] == handle["goal"],
        )

    def evaluate(self, handle, trajectory):
        return float(handle["position"] == handle["goal"])


def build(tasks):
    return LineWorld(tasks=tasks, version="line-world-v1")
