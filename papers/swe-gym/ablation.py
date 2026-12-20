from experiments import variants
from train import main

if __name__ == "__main__":
    main(
        {
            "all-traces": variants["all-traces"],
            "successful": variants["successful"],
            "last-action": variants["last-action"],
        }
    )
