"""Stateful tasks for the Grad Python SDK."""

from grad import Environment, Observation


class Search(Environment):
    max_turns = 2
    system_prompt = "First write SEARCH followed by keywords. After reading the result, reply with the name alone."

    def setup(self, task, rollout_id):
        return {"searched": False}

    def step(self, handle, action):
        if handle["searched"]:
            return Observation(done=True)
        handle["searched"] = True
        query = action.text.removeprefix("SEARCH").strip().lower().split()

        def score(t):
            return len(set(query) & set(t.metadata["document"].lower().split()))

        best = max(self.tasks, key=score)
        return Observation(
            text=best.metadata["document"] if score(best) else "No result"
        )

    def evaluate(self, handle, trajectory):
        return float(
            trajectory.expected_output.casefold()
            == trajectory.text.strip().rstrip(".").casefold()
        )


def build(tasks):
    return Search(tasks=tasks, version="search-v1")
