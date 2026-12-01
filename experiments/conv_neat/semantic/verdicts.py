"""Phase 4 close-out: per-structure verdicts, RESULTS.md and the semantic record (see README.md).

The readings and verdict words below are design text (drafts for Mike's review). Every number is read from the
committed results files (phase3/results.csv, readout/signatures_structures.csv, cases/flips_summary.json,
cases/edits.json, atlas/profile.json); none is typed.

    uv run python experiments/conv_neat/semantic/verdicts.py

Writes verdicts.json, RESULTS.md, and experiments/conv_neat/explanations/mnist10_ws50k_semantic.json (the operation
stream of mnist10_ws50k.json unchanged; the annotate ops carry the new reading, the previous one kept as
evidence.superseded; the replayed function is checked against the original record).
"""

import copy
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

SRC = os.path.join(ROOT, "experiments", "conv_neat", "explanations", "mnist10_ws50k.json")
DST = os.path.join(ROOT, "experiments", "conv_neat", "explanations", "mnist10_ws50k_semantic.json")

READ = {
 "S5": ("Top bar", "one story (3 digits)",
        "Fires when a stroke runs across the top of the digit or closes it off. Its firing votes for 2, 3 and 7; its "
        "silence votes for 4 and 6. 4s with a closed top, 6s whose top curls over and 7s whose top bar hooks at the "
        "left all move it and lose evidence for their digit.", "close_top_4"),
 "S8.2": ("Bottom stroke", "one story (3 digits; one failed prediction on 7s)",
          "Fires on an extra stroke at the bottom of the digit: a 1's base (which earns the 1 evidence back), a 9's "
          "tail curling left and a 4's short tail (which cost evidence).", None),
 "S8.4": ("Low curve", "one story (2 digits)",
          "Fires on bases and curves low in the digit. A plain 1 and a straight-stemmed 7 need it quiet; a 1 with a "
          "base or a 7 whose downstroke curves like a backward C wakes it and loses evidence.", None),
 "S2": ("Horizontal bars", "supported in 1 digit",
        "Fires on horizontal strokes. A plain 1 has none, so its silence is strong evidence for 1; a 1 with a base "
        "or serif pays for it.", "base_on_1"),
 "S6": ("Lower bars", "supported in 1 digit",
        "Horizontal strokes with the top bar discounted. On 1s it moves opposite to S2: a base or serif earns a "
        "little evidence back.", None),
 "S4": ("(no name yet)", "no story yet",
        "Its strongest role is as the hinge between 3 and 5 and between 7 and 9 (nearest flips). Only one within-"
        "digit property held (hooked 7s); the others failed or could not be decided.", None),
 "S8.3": ("(no name yet)", "no story yet", "Hinge for 8 to 0 and 0 to 5; its two tests failed or could not be decided.", None),
 "S7": ("(no name yet)", "no story yet", "Fires mostly on 2s and 7s; no within-digit property was found.", None),
 "S1.4": ("(no name yet)", "no story yet", "Fires on 8s (Mike: 'clean 8s'); nothing tested within a digit.", None),
 "S3": ("Near-silent", "vestige", "Zero on almost every image; nothing to read.", None),
}
NOT_REREAD = ["S1.1", "S1.2", "S1.3", "S8.1", "S1", "S8", "root"]


def main():
    res = list(csv.DictReader(open(os.path.join(HERE, "phase3", "results.csv"))))
    sig = list(csv.DictReader(open(os.path.join(HERE, "readout", "signatures_structures.csv"))))
    share = {c: sum(abs(float(r[c])) for r in sig) for c in sig[0] if c != "digit"}
    tot = sum(share.values())
    share = {k: v / tot for k, v in share.items()}
    flips = json.load(open(os.path.join(HERE, "cases", "flips_summary.json")))
    edits = {e["id"]: e for e in json.load(open(os.path.join(HERE, "cases", "edits.json")))}
    prof = {a["name"]: a for a in json.load(open(os.path.join(HERE, "atlas", "profile.json")))["annotations"]}
    pre = {p["id"]: p for p in json.load(open(os.path.join(HERE, "phase3", "preregistration.json")))["properties"]}
    hinges = {}
    for d, v in flips["by_digit"].items():
        for h in v["top_hinges"]:
            hinges.setdefault(h["structure"], []).append(f"{d}→{h['becomes']} ({h['n']})")
    V = {}
    for s, (name, verdict, reading, edit) in READ.items():
        tests = [{"property": r["property"], "digit": int(r["digit"]), "with": pre[r["property"]]["with"], "predicted": r["predicted"],
                  "auc": r["auc"], "ci": [r["ci_low"], r["ci_high"]], "holds": r["holds"], "auc_mike": r["auc_on_mike_labels"],
                  "auc_ink_adjusted_post_hoc": r["auc_ink_adjusted_post_hoc"], "kappa": r["kappa"]}
                 for r in res if r["structure"] == s]
        V[s] = {"name": name, "verdict": verdict, "reading": reading, "share_of_vote": share.get(s),
                "fires_on": [r["digit"] for r in prof[s]["by_digit"] if r["auc_vs_rest"] >= 0.6] if s in prof else [],
                "tests": tests, "nearest_flip_hinges": hinges.get(s, []), "edit": edits.get(edit) if edit else None}
    json.dump(V, open(os.path.join(HERE, "verdicts.json"), "w"), indent=1)
    write_results(V, share, flips, edits)
    write_record(V)


KAPPA_MIN = 0.3   # design choice: below this the two labellers disagree too much for the property to decide anything


def mark(x):
    if x["kappa"] == "" or float(x["kappa"]) < KAPPA_MIN:
        return "?"
    return "✓" if x["holds"] == "True" else "✗"


def write_results(V, share, flips, edits):
    old = {o["params"]["name"]: o["params"]["display_name"] for o in json.load(open(SRC))["operations"] if o["type"] == "annotate"}
    named = sum(V[s]["share_of_vote"] or 0 for s in V if V[s]["verdict"].startswith(("one story", "supported")))
    L = ["# Bottom-up semantic reading of the ws50k network: results", "",
         "Generated by `verdicts.py` from the committed results files; the regenerate commands are in README.md.",
         "Readings and verdict words are drafts for review. In the tests column ✓ = the preregistered prediction held "
         "(AUC >= 0.75), ✗ = it did not, ? = undecided (labeller agreement kappa < 0.3).", "",
         "## Per structure", "",
         "| Structure | Working name | Previous reading (behaviour-first) | Verdict | Share of the vote | Fires on (AUC >= 0.6) | Within-digit tests (AUC; on Mike's labels; kappa) | Nearest-flip hinges |",
         "|---|---|---|---|---|---|---|---|"]
    for s, v in V.items():
        t = "; ".join(f"{x['property']} {x['predicted']} {x['auc'] or 'n/a'} {mark(x)} ({x['auc_mike'] or '–'}; κ {x['kappa']})" for x in v["tests"]) or "–"
        sh = f"{v['share_of_vote']:.0%}" if v["share_of_vote"] is not None else "–"
        L.append(f"| {s} | {v['name']} | {old.get(s, '–')} | {v['verdict']} | {sh} | {', '.join(map(str, v['fires_on'])) or '–'} | {t} | {', '.join(v['nearest_flip_hinges']) or '–'} |")
    ct, bo = edits["close_top_4"], edits["base_on_1"]
    L += ["", f"Structures with a supported reading carry {named:.0%} of the vote (sum of |evidence| in the digit signatures).",
          f"Not re-read in this round (earlier behaviour-first readings stand): {', '.join(NOT_REREAD)}.", "",
          "## Flips", "",
          f"Feature space: {flips['share_flippable_by_one_structure']:.0%} of the {flips['n_correct']} correctly read held-out images change their read "
          "when one structure's terms move part of the way to their average on another digit (cases/flips_summary.json).", "",
          f"Stroke edits: closing the top of {ct['n']} open-top 4s flips {ct['test']['flip_rate']:.0%} of them "
          f"(control {ct['control']['flip_rate']:.0%}); S5 carries {ct['test']['share_of_margin_change_from_structure']:.0%} of the margin change "
          f"and putting S5's terms back undoes {ct['test']['put_back_undoes']:.0%} of the flips. "
          f"A base under {bo['n']} plain 1s flips {bo['test']['flip_rate']:.1%} (control {bo['control']['flip_rate']:.1%}): "
          "the structures move as Phase 3 predicted (S2, S8.4 against; S6, S8.2 for) and cancel (cases/edits.json).", "",
          "## Not covered", "",
          "Names are tested within one to three digits each, not across all digits; S4, S8.3, S7 and S1.4 have no reading; "
          "four properties were undecided because the labellers disagreed; where in the image a feature fires is out of scope."]
    open(os.path.join(HERE, "RESULTS.md"), "w").write("\n".join(L) + "\n")


def write_record(V):
    from explaneat.conv.model_state import load_record
    import torch
    rec = json.load(open(SRC))
    new = copy.deepcopy(rec)
    new["label"] = "mnist10_ws50k_semantic"
    for op in new["operations"]:
        if op["type"] != "annotate" or op["params"]["name"] not in V:
            continue
        p, v = op["params"], V[op["params"]["name"]]
        old = {"display_name": p["display_name"], "hypothesis": p["hypothesis"], "evidence": p.get("evidence")}
        p["display_name"] = v["name"]
        p["hypothesis"] = f"{v['name']} ({v['verdict']}): {v['reading']}"
        p["evidence"] = {"method": "bottom-up semantic reading (experiments/conv_neat/semantic)", "verdict": v["verdict"],
                         "main_exit": (old["evidence"] or {}).get("main_exit"), "tests": v["tests"],
                         "nearest_flip_hinges": v["nearest_flip_hinges"], "share_of_vote": v["share_of_vote"],
                         "source": "experiments/conv_neat/semantic/verdicts.json", "superseded": old}
    json.dump(new, open(DST, "w"), indent=1)
    e0, _, _, _ = load_record(SRC)
    e1, _, _, _ = load_record(DST)
    x = torch.rand(8, 1, 28, 28, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    d = float((e0.state.forward(x)[1] - e1.state.forward(x)[1]).abs().max())
    assert d == 0.0, d
    print("record written; replayed logits identical to the original record")


if __name__ == "__main__":
    main()
