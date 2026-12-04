"""A small, finalized "dev" run. It exercises the whole evidence chain so ``ww verify`` can be tested end to
end without a GPU. Its numbers are synthetic and labelled as such."""

from __future__ import annotations

from pathlib import Path

from weightwright.provenance.hashing import sha256_text
from weightwright.provenance.run import RunDir

_PROMPTS = ["What is 2 + 3?", "What is 7 * 6?", "What is 10 - 4?"]
_ANSWERS = ["5", "42", "7"]  # the last one is deliberately wrong
_REFERENCE = ["5", "42", "6"]


def make_dummy_run(runs_root: str | Path) -> tuple[RunDir, str]:
    run = RunDir.create(runs_root, kind="dummy", phase="dev")
    for i, prompt in enumerate(_PROMPTS):
        run.write_text(f"prompts/item-{i}.txt", prompt + "\n")
    correct = []
    for i, (ans, ref) in enumerate(zip(_ANSWERS, _REFERENCE, strict=True)):
        ok = ans == ref
        correct.append(ok)
        run.append_jsonl(
            "outputs/answers.jsonl",
            {
                "item": f"dummy/{i}",
                "output": ans,
                "reference": ref,
                "correct": ok,
                "sha256": sha256_text(ans),
            },
        )
    n = len(correct)
    mean = sum(correct) / n
    se = (mean * (1 - mean) / n) ** 0.5
    results = {
        "synthetic": True,
        "metrics": {
            "accuracy": {"n": n, "mean": mean, "se": se, "item_ids": [f"dummy/{i}" for i in range(n)]},
        },
    }
    run.write_json("results.json", results)
    acc = results["metrics"]["accuracy"]
    run.write_text(
        "report.md",
        "# Dummy run (synthetic data)\n\n"
        "This run only tests the evidence chain. Its numbers are synthetic.\n\n"
        f"- accuracy: {acc['mean']:.3f} (SE {acc['se']:.3f}, n = {acc['n']}), from results.json\n",
    )
    fingerprint = run.finalize()
    return run, fingerprint
