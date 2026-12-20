from experiments import variants
from train import main

if __name__ == "__main__":
    main(
        {
            "low-beta": variants["low-beta"],
            "dpo": variants["dpo"],
            "high-beta": variants["high-beta"],
        }
    )
