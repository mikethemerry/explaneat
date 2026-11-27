"""Rebuild explanations.csv (pre-registered 30, in verification order) and
explanations_heart100.csv (additional analysis) from explanations/*.json.

    uv run python experiments/10seed/build_explanations_csv.py [--dir explanations_v4 --suffix _v4]
--dir reads the records from another folder; --suffix writes <name><suffix>.csv (defaults unchanged);
--out-dir DIR writes every CSV into DIR instead (to rebuild and diff without touching the stored ones).
--labels a,b,c --name NAME.csv writes those records only, in that order, into NAME.csv (relative to this folder, or
absolute; e.g. the paper re-run, experiments/paper_rerun); --times FILE reads that explaining-time CSV instead of the
one named after --dir. A label without a trailing -s<seed> gets dataset = its first part and an empty seed.

When explaining_time<dir suffix>.csv exists (explaining_time.py, read-only DB; explaining_time_v4.csv for
--dir explanations_v4), n_leaf / n_composition are read from it (the explanation's operations in the
database; asserted equal to the record's counts) and three columns are appended after every existing one:
agent_minutes_db (the explaining time computed from the database's timestamped writes; see
explaining_time.py), agent_db_start, agent_db_end. claude_minutes stays the record's own start/end, for audit.

With DATABASE_URL set and the records imported (explaneat records import), each record is read from the
database's explanation_records table (Mike's current verification), else from its file."""
import csv, datetime as dt, json, os, sys
from explaneat.analysis.explanation_records import load_record_file
HERE = os.path.dirname(os.path.abspath(__file__))
_a = sys.argv[1:]
REC_DIR = _a[_a.index('--dir') + 1] if '--dir' in _a else 'explanations'
SUFFIX = _a[_a.index('--suffix') + 1] if '--suffix' in _a else ''
OUT_DIR = _a[_a.index('--out-dir') + 1] if '--out-dir' in _a else None
LABELS = _a[_a.index('--labels') + 1].split(',') if '--labels' in _a else None
NAME = _a[_a.index('--name') + 1] if '--name' in _a else None
assert (LABELS is None) == (NAME is None), '--labels and --name go together'
PRE = ['adult-s0','heart-s5','monk2-s2','heart-s0','heart-s1','monk2-s3','monk2-s4','adult-s1','monk2-s5','adult-s2',
       'monk2-s9','heart-s6','adult-s7','monk2-s7','monk2-s8','monk2-s0','adult-s4','heart-s9','heart-s4','heart-s2',
       'adult-s3','adult-s9','adult-s5','heart-s8','heart-s7','monk2-s6','heart-s3','adult-s8','adult-s6','monk2-s1']
H100 = [f'heart100-s{s}' for s in (5, 0, 1, 6, 9, 4, 2, 8, 7, 3)]
C100 = [f'churn100-s{s}' for s in (4, 1, 0, 7, 8, 2, 9, 3, 6, 5)]
C200 = [f'churn200-s{s}' for s in (1, 2, 4, 7, 9, 5, 3, 8, 0, 6)]

def mike_verified(r):
    mv = r.get('mike_verification') or {}
    # PREREG amendment 2026-11-18: record-level review (verified = true) counts; signoff-v1 optional.
    return bool(mv.get('verified'))


def signoff_columns(r):
    """The signoff-v1 summary (explaneat review signoff --write); empty until a genome is signed off.
    signoff_wrong = sentences marked wrong (all fixed before the sign-off could pass);
    signoff_error_bound = one-sided 95% Clopper-Pearson upper bound on the wrong share in the
    sampled strata (signoff_sample_wrong of signoff_sample_n)."""
    so = (r.get('mike_verification') or {}).get('signoff') or {}
    c = so.get('counts') or {}
    return dict(signoff_protocol=so.get('protocol', ''), signoff_date=(so.get('checked_at') or '')[:10],
                signoff_confirmed=c.get('confirmed', ''),
                signoff_wrong=(c.get('wrong', 0) + so.get('wrong_fixed', 0)) if so else '',
                signoff_unsure=c.get('unsure', ''), signoff_sample_n=so.get('sample_n', ''),
                signoff_sample_wrong=so.get('sample_wrong', ''), signoff_error_bound=so.get('error_bound_95', ''))


LEVELS_DIR = os.environ.get('EXPLANEAT_LEVELS_DIR') or os.path.join(HERE, '..', 'explanation_levels', 'levels')
LEVELS_COLUMNS = ('faithful_max_err', 'n_leaves', 'granularity', 'understood_fraction', 'closed_form_only_fraction',
                  'understood_fraction_verifier', 'understood_fraction_mike')
REVIEW_DIR = os.environ.get('EXPLANEAT_REVIEW_DIR') or os.path.join(HERE, 'review')
TIMES_CSV = os.path.join(HERE, 'explaining_time' + os.path.basename(REC_DIR.rstrip('/')).replace('explanations', '') + '.csv')
if '--times' in _a:
    TIMES_CSV = os.path.join(HERE, _a[_a.index('--times') + 1])
TIMES = {}
if os.path.exists(TIMES_CSV):
    with open(TIMES_CSV) as f:
        TIMES = {t['label']: t for t in csv.DictReader(f)}


def mike_leaf_fraction(r, l):
    """The share of the record's n_leaf_annotations leaves whose latest leaf verdict in
    review/<label>.verdicts.jsonl is 'understood' ('' when no leaf has a verdict, or the
    verdicts were given on another record set)."""
    p = os.path.join(REVIEW_DIR, f'{l}.verdicts.jsonl')
    n = r.get('n_leaf_annotations') or 0
    if not n or not os.path.exists(p):
        return ''
    last = {}
    with open(p) as f:
        for ln in f:
            if not ln.strip():
                continue
            d = json.loads(ln)
            t = d.get('target') or {}
            if t.get('kind') != 'leaf':
                continue
            if (d.get('context') or {}).get('records_dir', os.path.join('experiments/10seed', REC_DIR)) \
                    != os.path.join('experiments/10seed', REC_DIR):
                continue
            last[t.get('annotation_id')] = d.get('verdict')
    if not last:
        return ''
    return round(sum(1 for v in last.values() if v == 'understood') / n, 4)


def levels_columns(r, l):
    """The three levels of explanation (appended after every existing column; 2026-11-12).
    faithful_max_err and n_leaves come from the record itself; granularity (share of hidden
    units in a part at most 6 units wide, depth not penalised), understood_fraction (share of
    leaves whose concept probe grades meaningful) and closed_form_only_fraction come from
    experiments/explanation_levels/levels/<label>.json (compute_levels.py, read only) and are
    blank when that file is missing or was computed for another record set (its records_dir
    must be this run's --dir: the older records in explanations/ are other explanations of the
    same genomes). understood_fraction_verifier (2026-11-13, after the existing columns) is the
    blind verifier's share of leaves graded meaningful where a verdict exists, else blank. Both
    are automated screens. understood_fraction_mike (2026-11-13, last) is the measured level:
    the share of the record's leaves Mike graded understood in the review store
    (review/<label>.verdicts.jsonl, kind leaf, latest per leaf; verdicts given on this --dir
    only), blank until a leaf of the record has a verdict."""
    out = dict(faithful_max_err=r.get('function_preservation_max_abs_err', ''), n_leaves=r.get('n_leaf_annotations', ''),
               granularity='', understood_fraction='', closed_form_only_fraction='', understood_fraction_verifier='',
               understood_fraction_mike=mike_leaf_fraction(r, l))
    p = os.path.join(LEVELS_DIR, f'{l}.json')
    if os.path.exists(p):
        with open(p) as f:
            data = json.load(f)
        lv = data.get('levels') or {}
        if data.get('records_dir') != os.path.basename(REC_DIR) or data.get('genome_id') != r.get('genome_id'):
            lv = {}
        d, u = lv.get('decomposed') or {}, lv.get('understood') or {}
        out.update(granularity=d.get('granularity', ''), understood_fraction=u.get('understood_fraction', ''),
                   closed_form_only_fraction=u.get('closed_form_only_fraction', ''),
                   understood_fraction_verifier=u.get('understood_fraction_verifier', ''))
    return {k: ('' if v is None else v) for k, v in out.items()}


def db_columns(r, l):
    """(n_leaf, n_composition, appended columns) from explaining_time<suffix>.csv when it exists."""
    if not TIMES:
        return r['n_leaf_annotations'], r['n_composition_annotations'], {}
    t = TIMES[l]
    assert t['genome_id'] == r['genome_id'], l
    leaf, comp = int(t['n_leaf_db']), int(t['n_composition_db'])
    assert (leaf, comp) == (r['n_leaf_annotations'], r['n_composition_annotations']), \
        (l, 'database', (leaf, comp), 'record', (r['n_leaf_annotations'], r['n_composition_annotations']))
    return leaf, comp, dict(agent_minutes_db=float(t['db_minutes']), agent_db_start=t['db_start'], agent_db_end=t['db_end'])


def row(i, l):
    r = load_record_file(os.path.join(HERE, REC_DIR, f'{l}.json'))
    v = r['verified_by_orchestrator']; oc = v['op_counts']
    mins = (dt.datetime.fromisoformat(r['end']) - dt.datetime.fromisoformat(r['start'])).total_seconds() / 60
    n_leaf, n_comp, dbc = db_columns(r, l)
    seeded = l.rsplit('-', 1)[-1][:1] == 's' and l.rsplit('-', 1)[-1][1:].isdigit()
    return dict(order=i + 1, label=l, dataset=l.rsplit('-', 1)[0] if seeded else l.split('-', 1)[0],
                seed=int(l.rsplit('s', 1)[1]) if seeded else '', genome_id=r['genome_id'],
                protocol=r.get('protocol_version', 'pilot' if r.get('pilot') else 'v2'),
                structural_coverage=v['structural_coverage'], compositional_coverage_tool=v['compositional_coverage'],
                hierarchy_complete=v['hierarchy']['complete'], full_coverage=v['full_coverage'], within_budget=r['within_budget'],
                n_leaf=n_leaf, n_composition=n_comp,
                n_splits=oc.get('split_node', 0), n_identity=oc.get('add_identity_node', 0), n_consolidate=oc.get('consolidate_node', 0),
                hidden_nodes=r['hidden_nodes'], annot_monosemanticity=round(r['hidden_nodes_single_leaf_no_split'] / r['hidden_nodes'], 3),
                hidden_in_any_annotation=r.get('hidden_nodes_in_any_annotation'),
                function_preservation_max_abs_err=v['function_preservation_max_abs_err'],
                closed_form_max_abs_err=v['closed_form_max_abs_err'], numeric_max_abs_err=v['numeric_max_abs_err'],
                claude_minutes=round(mins, 1),
                # Mike's verification lives in the JSON record (key "mike_verification":
                # {"verified": bool, "minutes": float, "changes": str, "protocol", "signoff"}) so rebuilds
                # keep it. PREREG amendment 2026-11-18: verified_by_mike = record-level review (verified = true).
                verified_by_mike='yes' if mike_verified(r) else 'no',
                mike_minutes=r.get('mike_verification', {}).get('minutes', ''),
                mike_changes=r.get('mike_verification', {}).get('changes', ''),
                pilot=r.get('pilot', False), rule_agreement=r.get('rule_agreement', ''), vs_40gen=r.get('vs_40gen', ''),
                resisted=r['resisted'],
                **signoff_columns(r),
                **levels_columns(r, l),
                **dbc)

SETS = (((NAME, LABELS),) if LABELS else
        (('explanations.csv', PRE), ('explanations_heart100.csv', H100),
         ('../churn/explanations_churn100.csv', C100), ('../churn/explanations_churn200.csv', C200)))
for name, labels in SETS:
    rows = [row(i, l) for i, l in enumerate(labels) if os.path.exists(os.path.join(HERE, REC_DIR, f'{l}.json'))]
    if not rows:
        continue
    out = (os.path.join(OUT_DIR, os.path.basename(name)[:-4] + SUFFIX + '.csv') if OUT_DIR
           else os.path.join(HERE, name[:-4] + SUFFIX + '.csv'))
    if OUT_DIR:
        os.makedirs(OUT_DIR, exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(name, len(rows), 'rows;', sum(r['full_coverage'] for r in rows), 'full coverage')
