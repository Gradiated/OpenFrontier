"""Change one normalization at a time."""

from experiments import variants
from runtime import run
from train import train

if __name__ == "__main__":
    run(train, runs=variants)
