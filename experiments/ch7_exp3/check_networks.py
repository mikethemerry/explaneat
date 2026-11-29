"""Step 0 consistency check for Ch 7 Experiment 3 (read only): are the churn100, MONK-2 and
Adult genomes used by the churn studies (B, D2, F2; explaneat_dev, experiments/churn/runs_churn100.csv,
experiments/10seed/runs.csv) the networks Experiment 2 explains (frozen v4, explaneat_v4)?
Compares genome_data and explanation operations by SHA-256 of their sorted JSON.

    uv run python experiments/ch7_exp3/check_networks.py   # writes experiments/ch7_exp3/network_check.csv
"""
import csv
import hashlib
import json
from pathlib import Path

from sqlalchemy import create_engine, text

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DBS = {"dev": "postgresql://localhost/explaneat_dev", "v4": "postgresql://localhost/explaneat_v4"}


def ids():
    out = {}
    for r in csv.DictReader(open(REPO / "experiments/churn/runs_churn100.csv")):
        out[f"churn100-s{r['seed']}"] = r["genome_id"]
    for r in csv.DictReader(open(REPO / "experiments/10seed/runs.csv")):
        if r["dataset"] in ("monk2", "adult"):
            out[f"{r['dataset']}-s{r['seed']}"] = r["genome_id"]
    v4 = {f"churn100-s{r['seed']}": r["genome_id"]
          for r in csv.DictReader(open(REPO / "experiments/churn/explanations_churn100_v4.csv"))}
    return out, v4


def h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def snap(url, gids):
    out = {}
    with create_engine(url).connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for lab, gid in gids.items():
            g = c.execute(text("select genome_data from genomes where id = :i"), {"i": gid}).fetchone()
            ex = c.execute(text("select operations from explanations where genome_id = :i"),
                           {"i": gid}).fetchall()
            out[lab] = (h(g[0]) if g else "", ";".join(h(x[0]) for x in ex),
                        ";".join(str(len(x[0] or [])) for x in ex))
    return out


def main():
    gids, v4ids = ids()
    s = {k: snap(u, gids) for k, u in DBS.items()}
    rows = []
    for lab, gid in gids.items():
        d, v = s["dev"][lab], s["v4"][lab]
        rows.append({"network": lab, "genome_id": gid,
                     "same_id_as_v4_record": (v4ids.get(lab) == gid) if lab in v4ids else "",
                     "genome_data_same": bool(d[0]) and d[0] == v[0],
                     "explanation_ops_same": d[1] == v[1], "n_ops_dev": d[2], "n_ops_v4": v[2]})
    with open(HERE / "network_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{sum(r['genome_data_same'] for r in rows)}/{len(rows)} genomes identical; "
          f"{sum(r['explanation_ops_same'] for r in rows)}/{len(rows)} explanations identical")


if __name__ == "__main__":
    main()
