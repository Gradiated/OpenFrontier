"""Shared mechanics for the editable examples. Keep the experiment in train.py."""

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import random
import re
import math
import sys
import time
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, is_dataclass
from pathlib import Path
from urllib.parse import urlparse

import grad
from grad.training import Sampling


def records(path):
    """Keep labels and other grading columns out of the model prompt."""
    for line, task in enumerate(grad.load_tasks(path), 1):
        if task.messages:
            if type(task.metadata.get("passed")) is not bool or not any(
                m.get("role") == "assistant" for m in task.messages
            ):
                raise ValueError(f"{path}:{line} needs a labeled conversation")
        elif (
            not isinstance(task.expected_output, str)
            or not task.expected_output.strip()
        ):
            raise ValueError(f"{path}:{line} needs an answer string")
        elif task.metadata.get("rejected") == task.expected_output:
            raise ValueError(f"{path}:{line} has identical preference answers")
        yield task


def load_inputs(config):
    dataset = config.get("dataset")
    path = Path("datasets") / dataset / "train.jsonl" if dataset else None
    if config.get("environment"):
        return load_environment(config["environment"], path)
    if path is None:
        raise ValueError("Choose a training dataset or environment")
    tasks = list(records(path))
    if not tasks:
        raise ValueError(f"Empty training dataset: {path}")
    return None, tasks


def load_environment(name, path=None):
    """Use Harbor's task format. Only an explicit Python adapter bypasses the sandbox."""
    folder = Path("environments") / name
    # A paper can use one lightweight adapter without packaging a sandbox.
    if (
        not (folder / "task.toml").exists()
        and not (folder / "instruction.md").exists()
        and (folder / "environment.py").is_file()
    ):
        return python_environment(folder, path)
    tasks = grad.load_harbor(folder)
    for task in tasks:
        if not task.instruction.strip() or not (task.tests_dir / "test.sh").is_file():
            raise ValueError(f"{task.path} needs instruction.md and tests/test.sh")
    if len(tasks) == 1 and tasks[0].path == folder.resolve():
        settings = tasks[0].metadata.get("openfrontier", {})
        runtime = settings.get("runtime", "sandbox")
        if runtime == "python":
            return python_environment(folder, path)
        if runtime != "sandbox":
            raise ValueError(f"Unknown OpenFrontier runtime: {runtime}")
    if path is not None:
        raise ValueError("Sandbox tasks supply their own records")
    # Local DockerProvider uses the SDK matcher for verifier uploads and
    # standalone Dockerfile hashing. Compose handles its own build contexts.
    from grad.sandboxes.base import DockerIgnore

    for task in tasks:
        roots = [task.tests_dir]
        if task.spec.dockerfile and not task.spec.compose_file:
            roots.append(Path(task.spec.dockerfile).resolve().parent)
        for directory in roots:
            try:
                DockerIgnore.from_file(directory / ".dockerignore")
            except re.error as exc:
                raise ValueError(
                    f"Cannot parse {directory}/.dockerignore. Check the pattern and SDK compatibility."
                ) from exc
    env = grad.HarborEnvironment(tasks)
    return env, list(env.tasks)


def python_environment(folder, path=None):
    spec = importlib.util.spec_from_file_location(
        "paper_environment", folder / "environment.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = path or folder / "tasks.jsonl"
    tasks = (
        module.load_tasks(path)
        if hasattr(module, "load_tasks")
        else list(records(path))
    )
    if not tasks:
        raise ValueError(f"{path} needs at least one task")
    return module.build(tasks), tasks


class LocalTeacher:
    """Score sampled tokens on CPU so a single local trainer slot suffices."""

    def __init__(self, source):
        from transformers import AutoModelForCausalLM

        self.model = AutoModelForCausalLM.from_pretrained(source, dtype="auto").eval()

    def score_logprobs(self, pairs):
        import torch

        scores = []
        with torch.inference_mode():
            for prompt, completion in pairs:
                if not prompt or not completion:
                    raise ValueError("Teacher scoring needs a prompt and a completion")
                tokens = torch.tensor([list(prompt) + list(completion)])
                logits = self.model(input_ids=tokens, use_cache=False).logits[
                    0, len(prompt) - 1 : -1
                ]
                labels = tokens[0, len(prompt) :]
                scores.append(
                    (
                        -torch.nn.functional.cross_entropy(
                            logits.float(), labels, reduction="none"
                        )
                    ).tolist()
                )
        return scores


def parameters(train, config, runs=None):
    """Bind all calls before opening a trainer. Catch misspellings before spending."""
    if not runs or list(runs) != config["variants"]:
        raise ValueError("Provide one set of arguments per run")
    signature = inspect.signature(train)
    calls = {}
    for name, options in runs.items():
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
            raise ValueError(f"Invalid run name: {name}")
        kwargs = dict(options)
        if kwargs.keys() & {"steps", "env", "teacher"}:
            raise ValueError(
                "Choose steps, environment and teacher for the whole experiment"
            )
        if "steps" in signature.parameters:
            kwargs["steps"] = config["steps"]
        if "sampling" in signature.parameters:
            sampling = kwargs.get("sampling", {})
            if isinstance(sampling, dict):
                defaults = {k: config[k] for k in ("group_size", "max_tokens", "seed")}
                kwargs["sampling"] = Sampling(**{**defaults, **sampling})
        for key in ("env", "teacher"):
            if key in signature.parameters:
                kwargs[key] = None
        signature.bind(None, None, **kwargs)
        calls[name] = kwargs
    return calls


def invoke(train, trainer, tasks, kwargs, env, teacher):
    bound = kwargs.copy()
    if "env" in bound:
        bound["env"] = env
    if "teacher" in bound:
        bound["teacher"] = teacher
    return train(trainer, list(tasks), **bound)


def run(train, **options):
    """Script flags are optional. Notebooks can call compare() directly."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--from", dest="from_run", metavar="RUN@STEP")
    parser.add_argument("--max-steps", type=int, dest="steps")
    parser.add_argument("--max-cost-usd", type=float)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", dest="preview", action="store_true")
    action.add_argument("--check", action="store_true")
    overrides = {k: v for k, v in vars(parser.parse_args()).items() if v is not None}
    return compare(train, **{**options, **overrides})


def sources(dataset, environment):
    """Capture code and data actually available to the script, including adapter helpers."""
    paths = [*Path(".").glob("*.py"), Path("requirements.txt"), Path("runtime")]
    if dataset:
        paths.append(Path("datasets") / dataset / "train.jsonl")
    if environment:
        paths.append(Path("environments") / environment)
    digests = {}
    for entry in paths:
        for path in entry.rglob("*") if entry.is_dir() else [entry]:
            if any(
                part in {"__pycache__", ".git", ".venv", ".grad"} for part in path.parts
            ):
                continue
            if path.is_file() and path.suffix != ".pyc":
                with path.open("rb") as f:
                    digests[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(sorted(digests.items()))


def compare(
    train,
    *,
    name,
    model,
    runs,
    dataset=None,
    environment=None,
    teacher=None,
    group_size=1,
    max_tokens=256,
    steps=4,
    seed=11,
    max_cost_usd=2.0,
    local=False,
    check=False,
    preview=False,
    from_run=None,
    checkpoint_driver=None,
    fork_files=None,
):
    """Bind the requested calls and use Grad trainers only for a real comparison."""
    if not runs or not model or not (dataset or environment):
        raise ValueError(
            "Supply a model, at least one run and a dataset or Harbor task"
        )
    for value in (name, dataset, environment):
        if value is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", value):
            raise ValueError(f"Invalid name: {value}")
    if (
        not math.isfinite(max_cost_usd)
        or max_cost_usd <= 0
        or any(type(n) is not int or n < 1 for n in (steps, group_size, max_tokens))
    ):
        raise ValueError("Use positive steps, group size, token limit and budget")
    if dataset and not (Path("datasets") / dataset / "train.jsonl").is_file():
        raise ValueError(f"Missing datasets/{dataset}/train.jsonl")
    if environment:
        folder = Path("environments") / environment
        if not folder.is_dir():
            raise ValueError(f"Missing {folder}")
        if dataset and (
            folder.joinpath("task.toml").exists()
            or not folder.joinpath("environment.py").is_file()
        ):
            raise ValueError(
                "A Harbor package supplies its own tasks. Remove dataset or use a Python adapter."
            )
    config = dict(
        name=name,
        model=model,
        teacher=teacher,
        dataset=dataset,
        environment=environment,
        variants=list(runs),
        group_size=group_size,
        max_tokens=max_tokens,
        steps=steps,
        seed=seed,
        max_cost_usd=max_cost_usd,
    )
    from grad.project import branch
    from runtime.launch import select

    parent = branch(from_run)
    if parent:
        runs = select(runs, config, parent, checkpoint_driver)
    plan = dict(
        settings=config,
        target="local" if local else "cloud",
        script=Path(sys.argv[0]).name,
        input_sha256=sources(dataset, environment),
    )
    if checkpoint_driver and dataset:
        row_digest = plan["input_sha256"][f"datasets/{dataset}/train.jsonl"]
        if parent and parent["settings"].get("rows_sha256", row_digest) != row_digest:
            raise ValueError(
                "Changed training rows. Start a base fork to change the data order."
            )
        config["rows_sha256"] = row_digest
    if parent:
        plan["parent"] = {
            k: parent[k] for k in ("parent_id", "step", "cursor", "checkpoint_id")
        }
        plan["remaining_steps"] = config["steps"] - parent["step"]
    if local and teacher:
        plan["local_teacher"] = {"qwen/qwen3.5-4b": "Qwen/Qwen3.5-4B"}.get(
            teacher, teacher
        )
    return execute(
        train, plan, runs, check=check, preview=preview, parent=parent, fork_files=fork_files
    )


def verify_sources(plan):
    """Check checkout bytes, archived links and executable bits before spending."""
    links = set(plan.get("input_links", ()))
    modes = plan.get("input_execute_bits")
    for path, digest in plan["input_sha256"].items():
        if path in links:
            target = os.readlink(path).replace(os.sep, "/")
            actual = hashlib.sha256(b"link\0" + target.encode()).hexdigest()
            bits = 0
        else:
            with open(path, "rb") as source:
                bits = (
                    os.fstat(source.fileno()).st_mode & 0o111
                    if os.name == "posix"
                    else 0
                )
                actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != digest or (modes is not None and modes.get(path, 0) != bits):
            raise ValueError(
                f"{path} changed while starting. Review the script with --plan and retry."
            )


def execute(
    train, plan, runs=None, *, check=False, preview=False, parent=None, fork_files=None
):
    config = plan["settings"]
    calls = parameters(train, config, runs)
    plan["parameters"] = {
        label: {
            k: asdict(v) if is_dataclass(v) else v
            for k, v in kwargs.items()
            if k not in ("teacher", "env")
        }
        for label, kwargs in calls.items()
    }
    if "env" in inspect.signature(train).parameters and not config["environment"]:
        raise ValueError("Pass an environment to run() for this method")
    if preview:
        print(json.dumps(plan, indent=2))
        return plan
    if check:
        from runtime.check import check as verify

        result = verify(config, train, runs)
        result["parameters"] = plan["parameters"]
        for args in result["parameters"].values():
            if "steps" in args:
                args["steps"] = result["steps"]
        result["inputs"] = {
            k: v
            for k, v in plan["input_sha256"].items()
            if k.startswith(("datasets/", "environments/"))
        }
        print(json.dumps(result))
        return result
    env, tasks = load_inputs(config)
    if env is None and "env" in inspect.signature(train).parameters:
        raise ValueError("Pass an environment to run() for this method")
    if (
        isinstance(env, grad.HarborEnvironment)
        and "env" not in inspect.signature(train).parameters
    ):
        raise ValueError(
            "This method needs training records. Choose a Python adapter or a method that takes env."
        )
    # uv may have installed dependencies between planning and this process.
    # Check all sources after reading them and before opening a paid session.
    verify_sources(plan)
    random.Random(config["seed"]).shuffle(tasks)
    local = plan["target"] == "local"
    sessions = len(config["variants"]) + int(bool(config["teacher"]) and not local)
    cap = config["max_cost_usd"] / sessions
    outputs = {}
    if Path(".grad").is_symlink() or Path(".grad/runs").is_symlink():
        raise ValueError("Expected local Grad state")
    folder = Path(".grad/runs") / f"{config['name']}-{time.time_ns()}"
    folder.mkdir(parents=True)
    (folder / "plan.json").write_text(json.dumps(plan, indent=2))
    with ExitStack() as stack:
        if isinstance(env, grad.HarborEnvironment):
            stack.callback(env.provider.close)
        client = stack.enter_context(grad.Grad(profile="local" if local else None))
        loopback = urlparse(client.base_url).hostname in (
            "localhost",
            "127.0.0.1",
            "::1",
        )
        if loopback and not local:
            raise ValueError(
                "Selected a local endpoint. Use --local or choose a cloud profile."
            )
        if local and not loopback:
            raise ValueError(
                "Local training needs a loopback profile. Run grad local up -d first."
            )
        from grad.project import destination
        from runtime.launch import launch_inputs

        launch = launch_inputs(client, plan, fork_files)
        verify_sources(plan)
        target = destination(client, parent)
        print(
            f"{plan['target']} · project {target.project_id} · total cap ${config['max_cost_usd']:.2f}",
            file=sys.stderr,
        )
        teacher = None
        if local and config["teacher"]:
            teacher = LocalTeacher(plan["local_teacher"])
        elif config["teacher"]:
            sampler = stack.enter_context(
                client.trainers.open_sampler(config["teacher"], max_cost_usd=cap)
            )
            # The separate sample-only trainer never updates its weights.
            sampler.wait_ready(timeout_s=600)
            teacher = grad.TrainerTeacher(sampler.trainer, weights="current")
        for variant in config["variants"]:
            name = (
                variant if config["name"] == variant else f"{config['name']}-{variant}"
            )
            open_session = client.trainers.resume if parent else client.trainers.create
            with open_session(
                target.checkpoint_id if parent else config["model"],
                project_id=target.project_id,
                launch={
                    **launch,
                    "variant": variant,
                    "parameters": plan["parameters"][variant],
                },
                name=name,
                total_steps=config["steps"],
                max_cost_usd=cap,
            ) as trainer:
                print(f"{variant} · {trainer.id}", file=sys.stderr)
                if trainer.console_url:
                    print(trainer.console_url, file=sys.stderr)
                trainer.wait_ready(timeout_s=600)
                print("Trainer ready. Sampling answers…", file=sys.stderr)
                if parent:
                    if (
                        trainer.step != parent["step"]
                        or trainer.model != config["model"]
                    ):
                        raise ValueError("Restored step or model mismatch")
                    calls[variant]["cursor"] = parent["cursor"]
                    calls[variant]["start"] = parent["step"]
                view = (
                    grad.training.branch_curve(
                        parent["metrics"], step=parent["step"], total=config["steps"]
                    )
                    if parent
                    else nullcontext()
                )
                with view:
                    invoke(train, trainer, tasks, calls[variant], env, teacher)
                artifact = trainer.export(name=name).result().ref
                outputs[variant] = {
                    "trainer": trainer.id,
                    "artifact": artifact,
                    "console_url": trainer.console_url,
                }
                (folder / "results.json").write_text(json.dumps(outputs, indent=2))
                print(f"Exported {artifact}", file=sys.stderr)
        parent_artifact = None
        if parent:
            child_id = outputs[parent["variant"]]["trainer"]
            [record] = client.projects.runs(target.project_id, run_id=child_id)
            if (
                record["parent_id"] != parent["parent_id"]
                or record["parent_step"] != parent["step"]
            ):
                raise ValueError(
                    "Parent lineage does not match the selected checkpoint"
                )
            parent_artifact = record.get("parent_artifact")
    # Promote only complete comparisons. A failed export leaves the last one usable.
    latest = {
        "script": plan["script"],
        "workspace_id": target.workspace_id,
        "base_url": client.base_url,
        "models": [output["artifact"] for output in outputs.values()],
        "project_id": target.project_id,
        "child": outputs[parent["variant"]]["trainer"] if parent else None,
        "parent": parent["parent_id"] if parent else None,
        "parent_artifact": parent_artifact,
        "path": str(folder),
    }
    marker = folder / "latest.json"
    marker.write_text(json.dumps(latest, indent=2))
    marker.replace(Path(".grad/latest.json"))
    result = {"runs": outputs, "path": str(folder)}
    print(json.dumps(result))
    return result
