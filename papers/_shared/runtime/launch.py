"""Private launch inputs and checkpoint handoff for a local Python driver."""

import os
import platform
import uuid
import grad
from pathlib import Path


def select(runs, config, parent, driver):
    """Select a single call, retaining an editable group size and a total target."""
    label = parent["variant"]
    original = parent["settings"]
    if not driver or parent["driver"] != driver or label not in runs:
        raise ValueError(
            "Unsupported checkpoint driver or variant. Run its original entrypoint."
        )
    for key in ("seed", "dataset", "environment"):
        if original[key] != config[key]:
            raise ValueError(
                f"Changed {key}. Start a base fork to change the data order."
            )
    step, cursor = parent["step"], parent["cursor"]
    if type(step) is not int or type(cursor) is not int or not 0 < step <= cursor:
        raise ValueError("Invalid training cursor")
    config.update(
        model=original["model"],
        variants=[label],
        steps=original["steps"],
        max_tokens=original["max_tokens"],
    )
    if step >= config["steps"]:
        raise ValueError("Checkpoint is already at the target step")
    return {label: runs[label]}


def snapshot(client, plan, extras):
    """The fork resolver materializes OpenFrontier's shared files before capture."""
    settings = plan["settings"]
    files = [
        "grad.toml",
        "train.py",
        "experiments.py",
        "requirements.txt",
        "runtime/__init__.py",
        "runtime/check.py",
        "runtime/driver.py",
        "runtime/launch.py",
        "runtime/prepare.py",
        *extras,
        f"datasets/{settings['dataset']}/train.jsonl",
        f"environments/{settings['environment']}/environment.py",
    ]
    paths = [p for p in files if Path(p).is_file()]
    if not Path("runtime").is_symlink():
        return client.projects.snapshot(paths)
    # A Git checkout shares tracked helpers. Only resolve known repository paths.
    root = Path.cwd().parents[1]
    if not (root / ".git").exists() or Path.cwd().parent != root / "papers":
        raise ValueError("Use grad fork to materialize project inputs")

    resolved = {p: Path(p).resolve().relative_to(root).as_posix() for p in paths}
    for path in resolved.values():
        if not path.startswith(
            (
                f"papers/{Path.cwd().name}/",
                "papers/_shared/",
                "benchmarks/",
                "datasets/",
                "environments/",
            )
        ):
            raise ValueError("Unexpected shared input")
    captured = client.projects.snapshot(list(set(resolved.values())), root=root)
    return {p: captured[path] for p, path in resolved.items()}


def launch_inputs(client, plan, extras):
    config = plan["settings"]
    launch = {
        "id": os.getenv("GRAD_LAUNCH_ID") or uuid.uuid4().hex,
        "script": plan["script"],
        "settings": config,
        "input_sha256": plan["input_sha256"],
        "python": platform.python_version(),
        "sdk": grad.__version__,
    }
    if extras is not None:
        launch["files"] = snapshot(client, plan, extras)
    return launch
