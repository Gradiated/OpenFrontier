from experiments import variants
from train import main

if __name__ == "__main__":
    main(
        {
            "fixed": variants["fixed"],
            "progressive": variants["progressive"],
            "reverse": variants["reverse"],
            "long": variants["long"],
        }
    )
