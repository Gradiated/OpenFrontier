"""When a patch fails, should the agent explain what went wrong before trying again?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q + "\n" + m["before"] + "\n" + m["failure"], a
        return
    yield q + "\n" + m["before"] + "\n" + m["failure"], m["diagnosis"] + "\n" + a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"patch": variants["patch"], "reflect": variants["reflect"]}
    return run(
        train,
        runs=runs,
        name="agent-r",
        model="qwen/qwen3.5-2b",
        dataset="code-edits",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
