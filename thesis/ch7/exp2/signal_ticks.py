"""Signal-by-seed tick tables (Mike's layout): seeds 0-9 across the top, a tick where the signal
appears in that seed, and a lettered footnote only where a seed realises it differently from most.

Reads the detailed signal tables written by signal_tables.py (tables/exp2/exp2-signals-<set>.tex),
so the presence and realisation codes are exactly those; writes tables/exp2/exp2-signalticks-<set>.tex
and data/signalticks.json (for the HTML preview).

Size column: the signal's logit-contribution SD (clipped, the tick rule's quantity) over the seeds
that carry it, median (min-max), read from the files the ticks come from: ``sd_robust`` of
experiments/{adult,churn}_signals/matrix.csv, ``sd_contribution`` of
experiments/heart100_audit/linear_core.csv, ``sd`` of experiments/heart100_audit/family_presence.csv
(a row's strongest family in the seed, as its tick); for the row of linear terms present in every
seed, the SD of their combined contribution (experiments/signal_size/combined_linear.csv).

Caption title rows (total; train:test) and the two reference rows of the Model block (the better of
L1 and L2 logistic regression, and the EBM, test AUC) from experiments/benchmarks/benchmarks.csv
(experiment "1,2", the networks' split; row counts asserted equal to the runs CSVs).

    uv run python thesis/ch7/exp2/signal_ticks.py
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAB = HERE / "tables" / "exp2"
SETS = {"adult": "Adult", "churn": "Churn", "heart100": "Heart-100"}
LETTERS = "abcdefghijklmnopqrstuvwxyz"


import csv

ROOT = HERE.parents[2]
LIN_NOTE_OPP = "opposite direction to most seeds"
LIN_NOTE_PATTERN = "same overall direction, but its levels are weighted differently (pattern correlation below 0.9)"


def _rows(p):
    return list(csv.DictReader(open(ROOT / p)))


def linear_signals(key):
    """[(short name, [per-seed state], [per-seed clipped SD], term id)], state in {"ok", "opp", "weak", None}.

    One rule for all three sets (``explaneat/analysis/signal_presence.py``, applied by the analyses):
    a seed carries a linear term when the term's logit contribution (weight x input, the weight from
    the projection of the seed's logit on the linear columns) has an SD >= 0.10 logit on the training
    rows after clipping to the 1st-99th percentiles ("used"); 0.03-0.10 is "weak". Direction: "opp"
    when the contribution correlates <= 0 with the mean contribution of the seeds that carry it."""
    out = []
    if key in ("churn", "adult"):
        base = {"churn": "experiments/churn_signals", "adult": "experiments/adult_signals"}[key]
        names = {r["signal"]: re.sub(r"\s*\(.*\)$", "", r["name"]) for r in _rows(f"{base}/signals.csv")}
        per, sds = {}, {}
        for r in _rows(f"{base}/matrix.csv"):
            if not r["signal"].startswith("lin:"):
                continue
            st = None
            if r["presence"] == "used":
                assert r["used"] == "True"
                st = "opp" if r["direction"] == "opp" else "ok"
            elif r["presence"] == "weak":
                st = "weak"
            per.setdefault(r["signal"], [None] * 10)[int(r["seed"])] = st
            sds.setdefault(r["signal"], [None] * 10)[int(r["seed"])] = float(r["sd_robust"])
        for sig, states in per.items():
            if any(x in ("ok", "opp") for x in states):
                out.append((names.get(sig, sig), states, sds[sig], sig))
    else:  # heart100: the same rule, computed in experiments/heart100_audit/audit.py
        eff, sds = {}, {}
        for r in _rows("experiments/heart100_audit/linear_core.csv"):
            seed = int(r["network"].rsplit("-s", 1)[1])
            st = ({"used": r["direction"], "weak": "weak"}.get(r["presence"]))
            eff.setdefault(r["term"], [None] * 10)[seed] = st
            sds.setdefault(r["term"], [None] * 10)[seed] = float(r["sd_contribution"])
        for term, states in eff.items():
            if any(x in ("ok", "opp") for x in states):
                out.append((HEART_SHORT.get(term, term), states, sds[term], term))
    return out


HEART_SHORT = {"age": "age", "ca": "vessels coloured", "chol": "cholesterol", "cp=1": "typical angina",
               "cp=2": "atypical angina", "cp=3": "non-anginal pain", "exang=1": "exercise angina",
               "fbs=1": "fasting sugar above 120", "oldpeak": "ST depression", "restecg=1": "ECG ST-T abnormality",
               "restecg=2": "ECG LV hypertrophy", "sex=0": "female (vs male)", "slope=2": "flat ST slope",
               "slope=3": "downsloping ST slope", "thal=4": "thallium not recorded", "thal=6": "thallium fixed defect",
               "thal=7": "thallium reversible defect", "thalach": "maximum heart rate", "trestbps": "resting blood pressure"}


import statistics as _st
import sys as _sys

_sys.path.insert(0, str(HERE))
import per_run  # noqa: E402  (same numbers as the ten-run tables)
from explaneat.analysis.signal_presence import USED_SD, WEAK_SD  # noqa: E402  (the caption key's thresholds)

RUNKEY = {"adult": "adult", "churn": "churn100", "heart100": "heart100"}
COMBINED = "experiments/signal_size/combined_linear.csv"
BENCH = "experiments/benchmarks/benchmarks.csv"
BENCHKEY = {"adult": "adult", "churn": "churn", "heart100": "heart"}   # Heart-100 uses the Heart split


def bench(key):
    """The comparators of this set's split (experiments/benchmarks: experiment "1,2", the split
    the ten networks use): {model_key: row}. The runs' train/test row counts must equal the
    benchmark's (the split ids were checked against the experiments in explaneat_v4)."""
    B = {r["model_key"]: r for r in _rows(BENCH) if r["dataset"] == BENCHKEY[key] and r["experiment"] == "1,2"}
    p, f = per_run.RUNS[RUNKEY[key]]
    runs = per_run.rows(p, **f)
    assert len(runs) == 10 and {(r["n_train"], r["n_test"]) for r in runs} == {
        (B[k]["n_train"], B[k]["n_test"]) for k in ("lr_l1", "lr_l2", "ebm")}, key
    return B


def title_of(key):
    """Set name with its rows: "Churn (5,000 rows; 4,000:1,000 train:test)"."""
    b = bench(key)["lr_l2"]
    ntr, nte = int(b["n_train"]), int(b["n_test"])
    return f"{SETS[key]} ({ntr + nte:,} rows; {ntr:,}:{nte:,} train:test)"


def size_str(vals):
    """Size cell: median (min--max) of the carrying seeds' contribution SDs, 2 decimals; one value
    when one seed carries the signal; blank when none."""
    if not vals:
        return ""
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    return f"{_st.median(vals):.2f} ({min(vals):.2f}--{max(vals):.2f})"


def carried_sds(cells, sds):
    """The SDs of the seeds whose cell is ticked; each must pass the tick rule."""
    v = [sd for c, sd in zip(cells, sds) if c["tick"]]
    assert all(x is not None and x >= USED_SD for x in v), (cells, sds)
    return v


def med_iqr(v, fmt):
    """median (Q1--Q3) over the ten seeds (numpy's default linear quantiles)."""
    import numpy as _np
    q1, md, q3 = (float(x) for x in _np.percentile(v, [25, 50, 75]))
    return f"{fmt(md)} ({fmt(q1)}--{fmt(q3)})"


def metric_rows(key):
    R = per_run.study_rows(RUNKEY[key])
    num = lambda x: f"{round(x, 1):g}"   # counts: quartiles to one decimal
    auc = lambda x: f"{x:.3f}".lstrip("0")
    spec = [("Test AUC", "test_auc", auc), ("Train AUC", "train_auc", auc),
            ("Inputs used", "inputs", str), ("Hidden nodes", "hidden", str), ("Connections", "conns", str),
            ("Skip connections", "skips", str), ("Skippiness", "skippiness", lambda x: f"{x:.2f}"),
            ("Density", "density", lambda x: f"{x:.2f}"), ("Depth", "depth", str)]
    rows = [{"group": "Model"}]
    B = bench(key)
    assert all(B[k]["test_metric"] == "auc" for k in ("lr_l1", "lr_l2", "ebm")), key
    lr = max(("lr_l1", "lr_l2"), key=lambda k: float(B[k]["test_value"]))   # the better logistic regression
    ref = [(f"Logistic regression ({'L1' if lr == 'lr_l1' else 'L2'}), test AUC", lr), ("EBM, test AUC", "ebm")]
    for label, k, fmt in spec:
        v = [r[k] for r in R]
        vals = [fmt(x) for x in v]
        if k in ("test_auc", "train_auc"):  # bold the best seed (ties at the displayed precision)
            best = max(vals)
            vals = [rf"\textbf{{{x}}}" if x == best else x for x in vals]
        rows.append({"metric": True, "name": label, "vals": vals, "summary": med_iqr(v, num if fmt is str else fmt)})
        if k == "train_auc":   # reference fits, one value each (in the median column)
            for rl, mk in ref:
                rows.append({"metric": True, "name": rl, "vals": [""] * 10, "summary": auc(float(B[mk]["test_value"]))})
    parts = [r["leaf"] + r["comp"] for r in R]
    rows.append({"metric": True, "name": "Parts (annotations)", "vals": [str(x) for x in parts],
                 "summary": med_iqr(parts, num)})
    # first-order parts: the root's direct children (data/hierarchy.json, extract_db.hierarchy, read only)
    H = json.loads((HERE / "data" / "hierarchy.json").read_text())[RUNKEY[key]]
    first = [H[str(i)]["first_order"] for i in range(10)]
    assert [H[str(i)]["n_annotations"] for i in range(10)] == parts, (key, "hierarchy.json disagrees with the records")
    rows.append({"metric": True, "name": "First-order parts (below the whole model)", "vals": [str(x) for x in first],
                 "summary": med_iqr(first, num)})
    # explaining time (the agent's, from the database's timestamped writes) and Mike's verification time
    # (the record's mike_verification.minutes); per_run.study_rows reads both
    mins = lambda x: f"{x:.0f}"
    for label, k in (("Explaining time, agent (min)", "agent"), ("Verification time, author (min)", "mike")):
        v = [r[k] for r in R]
        have = [x for x in v if x is not None]
        summ = med_iqr(have, mins) + ("" if len(have) == 10 else f" [$n={len(have)}$]")
        rows.append({"metric": True, "name": label, "vals": [mins(x) if x is not None else "--" for x in v],
                     "summary": summ})
    return rows


def linear_rows(key, notes):
    sigs = linear_signals(key)
    always = [n for n, st, *_ in sigs if all(x == "ok" for x in st)]
    # the combined contribution of the always-present terms (experiments/signal_size/combined_linear.py,
    # which finds the same group from the same files)
    comb = [r for r in _rows(COMBINED) if r["set"] == RUNKEY[key]]
    assert [int(r["seed"]) for r in comb] == list(range(10)), key
    assert all(r["terms"].split() == [t for n, st, _, t in sigs if n in always] for r in comb), key
    rows = [{"group": "Linear terms present in every seed, same direction"},
            {"name": ", ".join(x[:1].upper() + x[1:] if i == 0 else x[:1].lower() + x[1:] for i, x in enumerate(always)),
             "usual": None, "cells": [{"tick": True, "note": None} for _ in range(10)], "count": 10,
             "size": size_str([float(r["sd_robust_combined"]) for r in comb])}]
    rest = [(n, st, sd) for n, st, sd, _ in sigs if n not in always]
    if rest:
        rows.append({"group": "Linear terms present in some seeds only, or with a direction that differs"})
    for n, st, sd in sorted(rest, key=lambda t: -sum(x in ("ok", "opp") for x in t[1])):
        cells = []
        for x in st:
            if x is None:
                cells.append({"tick": False, "note": None})
            elif x == "weak":
                cells.append({"tick": False, "weak": True, "note": None})
            elif x == "ok":
                cells.append({"tick": True, "note": None})
            else:
                cells.append({"tick": True, "note": notes.setdefault(LIN_NOTE_OPP, LETTERS[len(notes)])})
        rows.append({"name": n[:1].upper() + n[1:], "usual": None, "cells": cells,
                     "count": sum(c["tick"] for c in cells), "size": size_str(carried_sds(cells, sd))})
    return rows


def nonlin_sds(key):
    """Bold row label of the detailed table -> per-seed clipped SD of the signal (the tick's source)."""
    from make_assets import SIG_NAME, tx
    from signal_tables import FAM_ROWS, fam_key
    if key in ("adult", "churn"):
        base = {"churn": "experiments/churn_signals", "adult": "experiments/adult_signals"}[key]
        lab = {r["signal"]: (tx(r["name"]) if key == "adult" else SIG_NAME.get(r["signal"], tx(r["name"])))
               for r in _rows(f"{base}/signals.csv")}
        out = {}
        for r in _rows(f"{base}/matrix.csv"):
            out.setdefault(lab[r["signal"]], [None] * 10)[int(r["seed"])] = (
                float(r["sd_robust"]), r["used"] == "True")
        return out
    out = {lab: [None] * 10 for k, (lab, _) in FAM_ROWS.items()}
    key_lab = {k: lab for k, (lab, _) in FAM_ROWS.items()}
    for r in _rows("experiments/heart100_audit/family_presence.csv"):
        row, s = out[key_lab[fam_key(r["row_family"])]], int(r["seed"])
        sd = float(r["sd"])   # a row's strongest family in the seed (its tick takes the strongest state)
        if row[s] is None or sd > row[s][0]:
            row[s] = (sd, r["presence"] == "used")
    return out


def kind(code: str) -> str | None:
    """Map a detailed-table cell to (present?, variant type). None = absent."""
    c = code.strip()
    if not c:
        return None
    if c == r"\checkmark":
        return "std"
    if c == "w":
        return "weak"
    if c == "opp":
        return "opp"
    if c == "H":
        return "H"
    if c == "G":
        return "G"
    if re.fullmatch(r"S\d+", c):
        return "S"
    m = re.fullmatch(r"(\d*)\$?(\\pm|\+|-)\$?", c)
    if m:
        return {"\\pm": "pm", "+": "plus", "-": "minus"}[m.group(2)]
    return "std"


DESC = {
    "opp": "opposite direction to most seeds",
    "H": "a single hinge",
    "G": "a single gate that also reads another input",
    "S": "split across several units",
    "plus": "raises risk",
    "minus": "lowers risk",
    "pm": "raises risk for some patients, lowers it for others",
}


def parse(path: Path):
    rows, cur_group = [], None
    for line in path.read_text().splitlines():
        s = line.strip()
        m = re.match(r"\\multicolumn\{12\}\{@\{\}l\}\{\\textit\{(.*)\}\}\s*\\\\", s)
        if m:
            cur_group = m.group(1)
            rows.append({"group": cur_group})
            continue
        if s.startswith(r"\textbf{") and s.endswith(r"\\"):
            cells = [c.strip() for c in s[:-2].split(" & ")]
            if len(cells) < 12:
                continue
            rows.append({"name": cells[0], "codes": cells[1:11], "group_of": cur_group})
    return rows


def build_set(key: str):
    rows = parse(TAB / f"exp2-signals-{key}.tex")
    nl_sd = nonlin_sds(key)
    notes: dict[str, str] = {}  # description -> letter
    out = metric_rows(key) + linear_rows(key, notes)

    def skip(g):
        return g is not None and ("inear core" in g or "no network" in g)

    for r in rows:
        if "group" in r:
            if not skip(r["group"]):
                out.append({"group": r["group"].replace(", strongest in the data first", ", most-used first")})
            continue
        if skip(r["group_of"]):
            continue
        kinds = [kind(c) for c in r["codes"]]
        present = [k for k in kinds if k is not None and k != "weak"]
        mode = Counter(present).most_common(1)[0][0] if present else None
        cells = []
        for k in kinds:
            if k is None:
                cells.append({"tick": False, "note": None})
                continue
            if k == "weak":   # 0.03-0.10 logit: shown as w, not counted (the shared presence rule)
                cells.append({"tick": False, "weak": True, "note": None})
                continue
            note = None
            if k != mode and k != "std":
                d = DESC.get(k)
                if d:
                    note = notes.setdefault(d, LETTERS[len(notes)])
            cells.append({"tick": True, "note": note})
        usual = DESC.get(mode) if mode not in (None, "std") else None
        if any(c["tick"] for c in cells):  # only signals present in at least one of the ten networks
            per = nl_sd[re.match(r"\\textbf\{(.*?)\}(:|$)", r["name"]).group(1)]
            assert [c["tick"] for c in cells] == [bool(x and x[1]) for x in per] or key == "heart100", r["name"]
            out.append({"name": r["name"], "usual": usual, "cells": cells,
                        "count": sum(c["tick"] for c in cells),
                        "size": size_str(carried_sds(cells, [x[0] if x else None for x in per]))})
    # within each group, most-used signals first, rarest at the bottom (stable: ties keep the data-strength order)
    grouped, cur = [], None
    for r in out:
        if "group" in r:
            cur = [r]; grouped.append(cur)
        else:
            cur.append(r)
    out = []
    for g in grouped:
        head, body = g[0], g[1:]
        if head["group"] != "Model":
            body = sorted(body, key=lambda r: (r["name"].startswith(r"\textbf{Other"), -r["count"]))
        out += [head, *body]
    # re-letter the notes in reading order so a, b, c appear top to bottom
    order = []
    for r in out:
        for c in r.get("cells", []):
            if c.get("note") and c["note"] not in order:
                order.append(c["note"])
    remap = {old: LETTERS[i] for i, old in enumerate(order)}
    for r in out:
        for c in r.get("cells", []):
            if c.get("note"):
                c["note"] = remap[c["note"]]
    legend = sorted(((remap[v], k) for k, v in notes.items() if v in remap))
    return out, legend


def to_tex(key, rows, legend):
    title = title_of(key)
    body = []
    for r in rows:
        if "group" in r:
            body.append(r"    \midrule" if body else "")
            body.append(rf"    \multicolumn{{13}}{{@{{}}l}}{{\textit{{{r['group']}}}}} \\")
            continue
        if r.get("metric"):
            body.append("    " + " & ".join([r["name"], *r["vals"], r["summary"], ""]) + r" \\")
            continue
        # Succinct label (Mike, 28 Nov 2026): the bold short name only; the full description stays in the detailed
        # tables (exp2-signals-<set>.tex). Heart-100's usual realisation is a direction of risk: kept as a short tag.
        m = re.match(r"(\\textbf\{.*?\})", r["name"])
        name = m.group(1) if m else r["name"]   # linear rows carry no bold name: kept as they are
        tag = {"raises risk": r"$\uparrow$\,risk", "lowers risk": r"$\downarrow$\,risk",
               "raises risk for some patients, lowers it for others": r"$\pm$\,risk"}.get(r["usual"] or "")
        if tag:
            name += rf" ({tag})"
        cells = []
        for c in r["cells"]:
            if not c["tick"]:
                cells.append("w" if c.get("weak") else "")
            else:
                cells.append(r"\checkmark" + (rf"\textsuperscript{{{c['note']}}}" if c["note"] else ""))
        body.append("    " + " & ".join([name, *cells, str(r["count"]), r["size"]]) + r" \\")
    notes = "; ".join(rf"\textsuperscript{{{l}}}\,{d}" for l, d in legend)
    # Caption: title and keys only (Mike, 20 Nov 2026); the presence rule's method is in the body text
    # (removed sentences: thesis/ch7/CAPTION_MOVED_TEXT.md). Thresholds from the shared rule's constants.
    # The keys go in a note under the table, inside the scaled box, so table and keys always fit the page
    # together; the caption keeps the title (Mike, 28 Nov 2026: the caption overflowed the page).
    caption_title = rf"{title}: the ten networks (columns), their numbers and the signals each carries; keys below the table."
    caption = (r"Model rows: median (interquartile range) over the ten seeds; bold AUC: the best seed; --: not recorded. "
               r"Logistic regression, EBM: one reference fit each on the same split. "
               rf"\checkmark: present (logit contribution SD $\ge$ {USED_SD:.2f}), counted in $n$; "
               rf"w: weak ({WEAK_SD:.2f}--{USED_SD:.2f}), not counted"
               + (rf"; letters: a seed that realises the signal differently from most: {notes}" if notes else "")
               + r". Size: the signal's logit-contribution SD over the seeds that carry it, median (range); "
                 r"for the always-present linear row, the SD of their combined contribution.")
    if key == "adult":
        caption += r" Positive class: income of at most \$50K."
    seeds = " & ".join(f"s{i}" for i in range(10))
    return "\n".join([
        "% Generated by thesis/ch7/exp2/signal_ticks.py -- do not edit by hand.",
        r"\begin{sidewaystable}",
        r"  \thesistablestyle[1]",
        r"  \centering",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{3pt}",
        r"  \renewcommand{\arraystretch}{1.05}",
        r"  \begin{adjustbox}{max totalheight=0.86\textwidth, max width=\textheight}",
        r"  \begin{minipage}{\textheight}",
        r"  \begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}X*{10}{c}cc@{}}",
        r"    \toprule",
        rf"    & {seeds} & \makecell{{median (IQR)\\ / $n$}} & Size \\",
        *[b for b in body if b != ""],
        r"    \bottomrule",
        r"  \end{tabularx}",
        r"  \par\smallskip",
        rf"  {{\raggedright\textit{{Keys.}} {caption}\par}}",
        r"  \end{minipage}",
        r"  \end{adjustbox}",
        rf"  \caption{{{caption_title}}}",
        rf"  \label{{tab:exp2-signalticks-{key}}}",
        r"\end{sidewaystable}",
        "",
    ])


def main():
    data = {}
    for key in SETS:
        rows, legend = build_set(key)
        tex = to_tex(key, rows, legend)
        (TAB / f"exp2-signalticks-{key}.tex").write_text(tex)
        data[key] = {"title": SETS[key], "rows": rows, "legend": legend, "tex": tex}
        print(f"wrote exp2-signalticks-{key}.tex: {sum('name' in r for r in rows)} signals, {len(legend)} note types")
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "signalticks.json").write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
