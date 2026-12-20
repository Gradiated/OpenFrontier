# Repository repair

A shop counts a return as a negative purchase. The [issue](instruction.md) asks for units sold, which should ignore returns. The test checks a mixed basket, an empty basket, all returns and two purchases.

Compare the two [recorded attempts](solution/traces.json). The passing attempt changes the sum. The failing one edits a comment. Each assistant action has an explanation and a bash command. Observations serve as context in the training examples.

Run `grad envs verify . --oracle --check-baseline` with Docker. For a larger codebase put a pinned checkout and its dependencies in the image. Keep the held-out tests outside the build context, and replay both a known fix and an unchanged checkout.
