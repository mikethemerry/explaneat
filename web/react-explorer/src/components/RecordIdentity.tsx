/**
 * Which explanation record is this: its study and where it is stored, and the genome's other
 * records (a genome explained in two record sets, e.g. the v3 record "adult-s3" and the v4 record
 * "10seed-v4.adult-s3"). Shown on the review page, in the Review & verify tab and in the model
 * summary, so an edit never lands on the wrong record unnoticed.
 */
import type { RecordRef } from "../api/summary";
import { hrefFor } from "../hooks/useUrlState";

export function RecordSourceLine({ source }: { source: Partial<RecordRef> & { study: string; storage: string; source: string } }) {
  return (
    <div className="record-identity" data-testid="record-identity">
      <span className="record-study" title="The record set (study) this record belongs to">{source.study}</span>
      <span className="hint">
        {source.storage === "db" ? (
          <>stored in the records database (exported to <code>{source.source}</code>)</>
        ) : (
          <>stored in the file <code>{source.location || source.source}</code></>
        )}
      </span>
    </div>
  );
}

export function OtherRecordsNotice({
  others,
  current,
  onShow,
}: {
  others: RecordRef[];
  current?: string | null;
  /** show another record in place (the Review & verify tab); else the links open its review page */
  onShow?: (label: string) => void;
}) {
  if (!others.length) return null;
  return (
    <div className="other-records-notice" role="note" data-testid="other-records">
      <strong>This genome has {others.length + 1} explanation records.</strong>{" "}
      {current ? <>You are looking at <code>{current}</code>. </> : null}
      Other {others.length === 1 ? "record" : "records"}:
      <ul>
        {others.map((o) => (
          <li key={o.label}>
            <a href={hrefFor(`/review/${encodeURIComponent(o.label)}`)}>
              <code>{o.label}</code>
            </a>{" "}
            <span className="hint">
              ({o.study}, {o.storage === "db" ? "database" : "file"} <code>{o.source}</code>
              {o.verified ? ", verified" : ", not verified"})
            </span>
            {onShow && (
              <>
                {" "}
                <button className="op-btn secondary small" onClick={() => onShow(o.label)}>show here</button>
              </>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}
