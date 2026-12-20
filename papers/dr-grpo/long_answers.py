"""Keep the training rows and group size fixed. Allow longer answers."""

from experiments import variants
from train import main

if __name__ == "__main__":
    main({"grpo": variants["grpo"], "dr-grpo": variants["dr-grpo"]}, max_tokens=1024)
