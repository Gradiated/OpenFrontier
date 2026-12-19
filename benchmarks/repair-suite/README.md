# Repository repairs

Two held-out issues test different parts of a coding agent.

- [Median](tasks/median/instruction.md) asks for a small fix in a single Python file. The tests cover unsorted inputs and empty lists.
- [Analytics](tasks/analytics/instruction.md) requires reading the active project from PostgreSQL and counting only that project’s events in ClickHouse. The verifier changes projects twice.

Each issue earns one point if the entire check passes. Report the mean and inspect both outcomes. A broken database should fail setup. The unchanged programs should score zero and the known fixes one.

Run `grad envs verify tasks --oracle --check-baseline` with Docker. From this directory use `grad eval --models "$MODEL" --benchmark . --plan`, then replace `--plan` with `--wait` to run. The synthetic databases are disposable, on a private Compose network with no published ports. Use the separate SWE-bench Verified package for a comparison on real issues.
