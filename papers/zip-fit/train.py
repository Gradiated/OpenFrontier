"""Which examples compress well alongside a target instruction?"""

from training import supervise


def select(tasks, enabled):
    import gzip

    ref = b"Convert a distance from kilometers to meters. Return digits only."

    def size(data):
        return len(gzip.compress(data, mtime=0))

    def distance(t):
        x = t.prompt.encode()
        return (size(ref + x) - min(size(ref), size(x))) / max(size(ref), size(x))

    return sorted(tasks, key=distance)[:8] if enabled else tasks[:8]


def train(trainer, tasks, *, steps=4, enabled=True):
    rows = select(tasks, enabled)
    supervise(trainer, rows, steps, lambda t: [(t.prompt, t.expected_output)])


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
