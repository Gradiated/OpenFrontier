"""Run a benchmark against the same held-out inputs for each model."""

import argparse
import hashlib
import json
import math
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlparse

import grad


def verify_import(client, dataset, version, source):
    # Versions accumulate rows. The public history has no reset marker, so
    # only a first import proves that no earlier training rows contributed.
    history = client.datasets.versions(dataset)
    entry = next((v for v in history if v.version == version), None)
    if (
        version != 1
        or not entry
        or entry.state != "ready"
        or entry.kind != "import"
        or not entry.job_id
    ):
        raise ValueError(
            "A pinned benchmark requires a clean benchmark import at version 1. "
            "Import the benchmark into a fresh dataset."
        )
    job = client.imports.get(entry.job_id)
    origin = job.source
    if (
        job.dataset != dataset
        or job.dataset_version != version
        or job.status != "completed"
        or origin.get("kind") != "hf"
        or not origin.get("benchmark")
        or origin.get("limit") is not None
        or job.dropped_count
        or not job.imported_count
        or any(
            origin.get(k) != source.get(k)
            for k in ("repo", "config", "split", "revision")
        )
    ):
        raise ValueError(
            "Dataset version does not match the pinned source. Import the full benchmark "
            "into an empty dataset and apply --limit during evaluation."
        )


def resolve_model(client, ref):
    if "@" not in ref and not ref.startswith("art_"):
        return ref
    artifact = client.artifacts.get(ref)
    if not (artifact.base_model or "").strip():
        raise ValueError(
            f"Cannot evaluate {ref}: the artifact has no base model. "
            "Choose a catalog model or an artifact with a recorded base model."
        )
    return artifact


def fingerprint(script):
    """Cover the benchmark, shared scoring helpers and local Harbor inputs."""
    root = Path(script).parent
    digest = hashlib.sha256()
    paths = list(root.glob("*.py")) + list((root / "tasks").rglob("*"))
    for path in sorted(paths):
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.parent != root and path.is_symlink():
            raise ValueError(f"Use regular files for portable task inputs: {path}")
        if path.is_file():
            with path.open("rb") as f:
                checksum = hashlib.file_digest(f, "sha256").hexdigest()
            digest.update(
                json.dumps(
                    [
                        path.relative_to(root).as_posix(),
                        path.stat().st_mode & 0o111,
                        checksum,
                    ]
                ).encode()
            )
    return digest.hexdigest()


def run(build, *, source, max_cost_usd):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--models", help="Comma-separated base models or exports")
    selection.add_argument(
        "--latest",
        action="store_true",
        help="Use the last complete comparison in this directory",
    )
    parser.add_argument(
        "--compare-parent",
        action="store_true",
        help="Include the original final export with the latest child",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--max-cost-usd", type=float, default=max_cost_usd)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true")
    action.add_argument(
        "--wait", action="store_true", help="Start paid sampling and wait for scores"
    )
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 100000:
        parser.error("Use a limit between 1 and 100000")
    if not math.isfinite(args.max_cost_usd) or args.max_cost_usd <= 0:
        parser.error("Use a positive finite sampler budget")
    if args.compare_parent and not args.latest:
        parser.error("--compare-parent requires --latest")
    latest = None
    if args.latest:
        marker = Path(".grad/latest.json")
        if not marker.is_file():
            parser.error(
                "No completed comparison here. Train first or supply --models."
            )
        latest = json.loads(marker.read_text())
        refs = latest["models"]
        if args.compare_parent:
            if len(refs) != 1 or not all(
                latest.get(k) for k in ("parent", "parent_artifact", "child")
            ):
                parser.error("No authorized final parent artifact for this launch")
            refs = [latest["parent_artifact"], refs[0]]
    else:
        refs = [ref.strip() for ref in args.models.split(",")]
    if not refs or not all(refs) or len(set(refs)) != len(refs):
        parser.error("Supply distinct, nonempty model references")
    script = Path(build.__code__.co_filename)
    digest = fingerprint(script)
    with ExitStack() as stack:
        test = build()
        if isinstance(test.env, grad.HarborEnvironment):
            stack.callback(test.env.provider.close)
        plan = dict(
            benchmark=test.name,
            models=refs,
            source=source,
            dataset=test.dataset,
            dataset_version=test.dataset_version,
            tasks=[t.id for t in test.tasks] if test.tasks else None,
            inputs_sha256=digest,
            samples=test.samples,
            max_tokens=test.max_tokens,
            max_turns=test.max_turns,
            thinking=test.thinking,
            temperature=test.temperature,
            aggregation="mean",
            limit=args.limit,
            max_cost_usd=args.max_cost_usd,
            target="local" if args.local else "cloud",
        )
        if not args.wait:
            print(json.dumps(plan, indent=2))
            return
        client = stack.enter_context(grad.Grad(profile="local" if args.local else None))
        loopback = urlparse(client.base_url).hostname in (
            "localhost",
            "127.0.0.1",
            "::1",
        )
        if args.local != loopback:
            parser.error("Select --local only for a loopback profile")
        if latest and (
            client.base_url != latest["base_url"]
            or client.whoami().workspace_id != latest["workspace_id"]
        ):
            parser.error("This comparison belongs to another workspace or server")
        if args.compare_parent:
            rows = client.projects.runs(latest["project_id"], run_id=latest["child"])
            if (
                len(rows) != 1
                or rows[0]["parent_id"] != latest["parent"]
                or rows[0].get("final_artifact") != refs[1]
                or rows[0].get("parent_artifact") != refs[0]
            ):
                parser.error("Parent lineage does not match the latest child")
        print(json.dumps(plan), file=sys.stderr)
        if source:
            verify_import(client, test.dataset, test.dataset_version, source)
        models = [resolve_model(client, ref) for ref in refs]
        bases = {m if isinstance(m, str) else m.base_model for m in models}
        samplers = {}
        for base in sorted(bases):
            sampler = stack.enter_context(
                client.trainers.open_sampler(
                    base, max_cost_usd=args.max_cost_usd / len(bases)
                )
            )
            sampler.wait_ready(timeout_s=600)
            samplers[base] = sampler
        policies = [
            samplers[m].policy("base", label=ref)
            if isinstance(m, str)
            else samplers[m.base_model].policy(m, label=ref)
            for ref, m in zip(refs, models, strict=True)
        ]
        if fingerprint(script) != digest:
            raise ValueError(
                "Benchmark inputs changed during startup. Check the files and retry."
            )
        ev = test.run(
            client, policies, limit=args.limit, max_concurrency=1 if test.tasks else 16
        )
        print(f"Eval {ev.id} · {ev.console_url}", file=sys.stderr)
        directory = Path(".grad/evals") / ev.id
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "plan.json").write_text(json.dumps(plan, indent=2))
        result = ev.wait(timeout=3600)
        output = {
            "id": ev.id,
            "summary": result.to_dict()["summary"],
            "cost_usd": sum(s.usage().get("cost_usd", 0) for s in samplers.values()),
        }
        (directory / "results.json").write_text(json.dumps(output, indent=2))
        print(json.dumps(output))
