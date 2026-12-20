from experiments import variants
from train import main

if __name__ == "__main__":
    main(
        {
            "actions": variants["actions"],
            "react": variants["react"],
            "last-action": variants["last-action"],
        }
    )
