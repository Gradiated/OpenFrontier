"""Each row supplies ordinary keyword arguments to train()."""

variants = {
    "grpo": {"standardize": True, "fixed_length": False},
    "fixed-length": {"standardize": True, "fixed_length": True},
    "center-only": {"standardize": False, "fixed_length": False},
    "dr-grpo": {"standardize": False, "fixed_length": True},
}


# Extra source files needed to edit and evaluate a fork of this project.
fork_files = [
    "ablation.py",
    "long_answers.py",
    *(
        f"benchmarks/{benchmark}/{name}"
        for benchmark in ("gsm8k", "math500")
        for name in ("benchmark.py", "evaluate.py", "grading.py", "requirements.txt")
    ),
]


def group_sizes():
    from train import main
    from grad.training import Sampling

    return main(
        runs={
            f"group-{size}": {"sampling": Sampling(group_size=size)}
            for size in (4, 8, 16)
        },
    )


if __name__ == "__main__":
    group_sizes()
