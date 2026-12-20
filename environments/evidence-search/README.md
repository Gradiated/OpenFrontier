# Evidence search

The question asks for the birthplace of a designer. Find the credit, look up the person and save the answer in a file. The agent sees a directory of short notes, including a second designer’s birth record.

Open [the attempts](solution/traces.json). Each turn records a short explanation, a bash action and its observation. ReAct can train from these records without starting Docker. During a live attempt the agent sees only the [instruction](instruction.md) and files under [environment/](environment/).

Run `grad envs verify . --oracle --check-baseline` with Docker. Try replacing the notes with your own reference material. Update the question, verifier and recorded turns together. Keep the two-hop benchmark separate from this training example.
