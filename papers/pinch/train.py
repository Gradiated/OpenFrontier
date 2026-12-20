"""How many translated instructions does a student need?"""

from grad.training import supervise


def select(tasks, enabled):
    english = [t for t in tasks if t.metadata["language"] == "en"]
    others = [t for t in tasks if t.metadata["language"] != "en"]
    if not english or not others:
        raise ValueError("Provide English and translated rows")
    rows = (english * 8)[:8]
    if enabled:
        rows[-1] = others[0]
    return rows


def train(trainer, tasks, *, steps=4, enabled=True):
    rows = select(tasks, enabled)
    supervise(trainer, rows, steps, lambda t: [(t.prompt, t.expected_output)])


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"english": variants["english"], "pinch": variants["pinch"]}
    return run(
        train,
        runs=runs,
        name="pinch",
        model="qwen/qwen3.5-2b",
        dataset="multilingual",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
