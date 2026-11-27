/**
 * Number formatting of the model summary (ModelSummary.tsx): an exact tie rounds to even, as
 * Python's format does, so medians and quartiles print as in the thesis tables (80.25 -> "80.2";
 * JS toFixed rounds ties away from zero). Test: tests/test_ui/test_summary_format_ts.py.
 */
export function fixed(v: number, d: number): string {
  const s = Math.abs(v).toFixed(100); // the double's exact decimal expansion (enough for |v| > 1e-15)
  const dot = s.indexOf(".");
  const rest = s.slice(dot + d + 1);
  if (!/^50*$/.test(rest)) return v.toFixed(d);
  const head = s.slice(0, dot + d + (d ? 1 : 0));
  const even = Number(head.replace(".", "").slice(-1)) % 2 === 0;
  const out = even ? head : (Number(head) + 10 ** -d).toFixed(d);
  return (v < 0 ? "-" : "") + out;
}

type Num = number | null | undefined;

/** d decimals, "—" when missing. */
export const dec = (d: number) => (v: Num) => (v == null || Number.isNaN(v) ? "—" : fixed(v, d));
/** a count; a median of counts keeps one decimal (15.75 -> "15.8"). */
export const int = (v: Num) => (v == null ? "—" : Number.isInteger(v) ? String(v) : fixed(v, 1));
/** a small error: 5.6e-16. */
export const sci = (v: Num) => (v == null ? "—" : v === 0 ? "0" : Math.abs(v) < 1e-3 ? v.toExponential(1) : v.toPrecision(2));
