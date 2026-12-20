"""Stateful tasks for the Grad Python SDK."""

from grad import Environment, Observation


class Calculator(Environment):
    max_turns = 2
    system_prompt = "First write only a calculation like 7 * 8. After the tool replies, give the number."

    def setup(self, task, rollout_id):
        return {}

    @staticmethod
    def calculate(text):
        import re

        m = re.fullmatch(r"\s*(-?\d{1,6})\s*([-+*])\s*(-?\d{1,6})\s*", text)
        if not m:
            return "Expected an expression like 2 + 3"
        a, op, b = m.groups()
        a, b = int(a), int(b)
        return str({"+": a + b, "-": a - b, "*": a * b}[op])

    def step(self, handle, action):
        if "result" in handle:
            return Observation(done=True)
        handle["result"] = self.calculate(action.text)
        return Observation(text=handle["result"])

    def evaluate(self, handle, trajectory):
        import re

        numbers = re.findall(r"-?\d+", trajectory.text)
        return float(bool(numbers) and numbers[-1] == trajectory.expected_output)


def build(tasks):
    return Calculator(tasks=tasks, version="arithmetic-tool-v1")
