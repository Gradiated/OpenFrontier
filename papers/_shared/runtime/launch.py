"""Private launch inputs and checkpoint handoff for a local Python driver."""

import json
import os
import platform
import sys
import uuid
import grad
from pathlib import Path


def branch():
    path = Path(".grad/fork.json")
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Expected local Grad state")
    return json.loads(path.read_text()) if path.exists() else None


def select(runs, config, parent):
    """Select a single call, retaining an editable group size and a total target."""
    label = parent["variant"]
    original = parent["settings"]
    if parent["driver"] != "dr-grpo-v1" or label not in runs:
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


def snapshot(client, plan):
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
        "ablation.py",
        "long_answers.py",
        f"datasets/{settings['dataset']}/train.jsonl",
        f"environments/{settings['environment']}/environment.py",
    ]
    for benchmark in ("gsm8k", "math500"):
        files.extend(
            f"benchmarks/{benchmark}/{name}"
            for name in (
                "benchmark.py",
                "evaluate.py",
                "grading.py",
                "requirements.txt",
            )
        )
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
                "papers/dr-grpo/",
                "papers/_shared/",
                "benchmarks/",
                "datasets/",
                "environments/",
            )
        ):
            raise ValueError("Unexpected shared input")
    captured = client.projects.snapshot(list(set(resolved.values())), root=root)
    return {p: captured[path] for p, path in resolved.items()}


def prepare(client, plan, parent, workspace):
    config = plan["settings"]
    launch = {
        "id": os.getenv("GRAD_LAUNCH_ID") or uuid.uuid4().hex,
        "script": plan["script"],
        "settings": config,
        "input_sha256": plan["input_sha256"],
        "python": platform.python_version(),
        "sdk": grad.__version__,
    }
    source = Path(".grad/source.json")
    if source.is_file() and not source.is_symlink():
        launch["revision"] = json.loads(source.read_text())["revision"]
    if config["name"] == "dr-grpo":
        launch["files"] = snapshot(client, plan)
    if (
        parent
        and "resource" not in parent
        and (
            client.base_url.rstrip("/") != parent["base_url"].rstrip("/")
            or parent.get("workspace_id") not in (None, workspace)
        )
    ):
        raise ValueError("Checkpoint belongs to another workspace or server")
    project = client.projects.current()
    print(
        f"{plan['target']} · project {project} · total cap ${config['max_cost_usd']:.2f}",
        file=sys.stderr,
    )
    grant = {}
    if parent:
        if "resource" in parent:
            from grad.project import restore

            grant["checkpoint_id"] = restore(client, parent)
        elif parent.get("publication_id"):
            grant = client.projects.fork(project, parent["publication_id"])
        else:
            grant["checkpoint_id"] = parent["checkpoint_id"]
    return project, launch, grant


def checkpoint(trainer, cursor, total):
    """Save only completed updates. A tied batch advances the cursor separately."""
    if not hasattr(trainer, "save_state"):
        return
    step = trainer.step
    if step in {2, 32, total}:
        trainer.save_state(
            f"step-{step}", metadata={"driver": "dr-grpo-v1", "cursor": cursor}
        ).result()
