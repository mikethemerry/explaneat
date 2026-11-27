"""Model summary number formatting (web/react-explorer/src/components/summaryFormat.ts): exact
ties round to even like Python's format, so the explorer prints medians and quartiles as the
thesis tables do. Runs the TypeScript with Node (bundled by esbuild from the UI's node_modules);
skipped when those are not installed."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

UI = Path(__file__).resolve().parents[2] / "web" / "react-explorer"
ESBUILD = UI / "node_modules" / ".bin" / "esbuild"

pytestmark = pytest.mark.skipif(not shutil.which("node") or not ESBUILD.exists(),
                                reason="needs Node and npm ci in web/react-explorer")

CASES = [(80.25, 1), (13.25, 1), (15.75, 1), (0.125, 2), (4.5, 0), (5.5, 0), (2.675, 2), (1.005, 2),
         (-2.5, 0), (0.1 + 0.2, 1), (60.5, 1), (0.9086262462077541, 3), (1.6255707762557077, 2)]

RUN = """
import { fixed } from "./fmt.mjs";
import { readFileSync } from "node:fs";
const cases = JSON.parse(readFileSync(process.argv[2], "utf8"));
console.log(JSON.stringify(cases.map(([v, d]) => fixed(v, d))));
"""


def test_fixed_matches_python_format(tmp_path):
    subprocess.run([str(ESBUILD), "src/components/summaryFormat.ts", "--bundle", "--format=esm",
                    "--platform=node", f"--outfile={tmp_path / 'fmt.mjs'}", "--log-level=warning"],
                   cwd=UI, check=True)
    (tmp_path / "run.mjs").write_text(RUN)
    (tmp_path / "cases.json").write_text(json.dumps(CASES))
    res = subprocess.run(["node", str(tmp_path / "run.mjs"), str(tmp_path / "cases.json")],
                         capture_output=True, text=True, check=True)
    assert json.loads(res.stdout) == [f"{v:.{d}f}" for v, d in CASES]
