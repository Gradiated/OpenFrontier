"""How many translated instructions does a student need?"""

from training import supervise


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


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
