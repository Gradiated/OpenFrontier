"""Keep the training rows and group size fixed. Allow longer answers."""

from experiments import variants
from runtime import run
from train import train

if __name__ == "__main__":
    run(
        train,
        runs={
            name: {**variants[name], "sampling": {"max_tokens": 1024}}
            for name in ("grpo", "dr-grpo")
        },
    )
