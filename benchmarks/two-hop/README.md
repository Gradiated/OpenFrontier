# Two-hop lookup

Which file should the agent read second? In two fictional archives a building points to a designer, who in turn points to a birthplace. Each question starts in a fresh container with a distractor. Neither archive is part of the training environment.

Score one point per correct answer file, ignoring case and surrounding whitespace. Average across questions. The verifier checks the result, so a correct guess also counts. Read the trajectory to distinguish a guess from a lookup.

Run `grad envs verify tasks --oracle --check-baseline` with Docker. From this directory use `grad eval --models "$MODEL" --benchmark . --plan`. Replace `--plan` with `--wait` to run a paid evaluation with up to eight bash-agent turns per attempt. These two examples check the pipeline. Use the HotpotQA package for a larger study.
