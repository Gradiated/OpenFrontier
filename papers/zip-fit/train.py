"""Which examples compress well alongside a target instruction?"""

from grad.training import supervise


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


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"first": variants["first"], "compression": variants["compression"]}
    return run(
        train,
        runs=runs,
        name="zip-fit",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
