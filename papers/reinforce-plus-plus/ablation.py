from experiments import variants
from train import main

if __name__ == "__main__":
    main(
        {
            "grpo": variants["grpo"],
            "reinforce-plus-plus": variants["reinforce-plus-plus"],
            "with-baseline": variants["with-baseline"],
        }
    )
