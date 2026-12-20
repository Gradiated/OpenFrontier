"""Change one normalization at a time."""

from experiments import variants
from train import main

if __name__ == "__main__":
    main(
        {
            "grpo": variants["grpo"],
            "fixed-length": variants["fixed-length"],
            "center-only": variants["center-only"],
            "dr-grpo": variants["dr-grpo"],
        }
    )
