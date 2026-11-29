import csv as _csv
from pathlib import Path as _Path

# The Kaiming sham numbers are read from the committed summary, not typed
# (experiments/churn/summarise_kaiming_sham.py -> kaiming_sham_summary.csv).
_KS = _Path(__file__).resolve().parents[4] / "experiments" / "churn" / "kaiming_sham_summary.csv"
with open(_KS) as _f:
    _ROWS = {(r["study"], r["regime"], r["quantity"], r["scope"]): r for r in _csv.DictReader(_f)}


def _r(study, quantity, scope, regime=""):
    return _ROWS[(study, regime, quantity, scope)]


def _a(study, quantity, scope, regime=""):
    return f"{float(_r(study, quantity, scope, regime)['median']):.3f}"


def _d(study, quantity, scope, regime="", p=True, ties=False):
    r = _r(study, quantity, scope, regime)
    out = f"{float(r['median']):+.3f}".replace("-", "−") + f", {int(float(r['n_positive']))}/{int(float(r['n_negative']))}"
    if ties and int(float(r["n_zero"])):
        z = int(float(r["n_zero"]))
        out += f", {z} {'tie' if z == 1 else 'ties'}"
    if p:
        pv = float(r["sign_test_p"])
        out += ", p < 0.001" if pv < 0.001 else (f", p = {pv:.3f}" if pv < 0.01 else f", p = {pv:.2f}")
    return out


def _c(study, quantity, scope, regime=""):
    r = _r(study, quantity, scope, regime)
    return f"{int(float(r['count_at_1']))}/{int(float(r['total']))}"


def _n(study, quantity, regime, field):
    return _r(study, quantity, "all draws", regime)[field]


_K = "experiments/churn/kaiming_sham_summary.csv"


EXP = {
    "id": "exp3",
    "num": "3",
    "title": "Pruning and grafting",
    "status": "complete",
    "prereg": "exploratory; each plan committed before its runs",
    "claim": ("An explanation names a network's parts precisely enough to act on them: removing the parts it "
              "flags as unsupported improves the network, and a part it names can be moved into another network, "
              "where it restores (or supplies) the signal, because of the trained weights it carries."),
    "methods": [
        ["Question", "Does an explanation name parts precisely enough to act on them? Two tests: pruning (remove the "
         "parts the explanation flags as unsupported, on Churn) and grafting (move a named part into another network: "
         "knockout and rescue on Churn, and the missing rule grafted into the wrong MONK-2 networks)."],
        ["Datasets and splits", "Churn: the ten churn100 networks of the ten-seed study on the 10-seed churn split "
         "(1,000-row test split); early-stopping runs use a stratified 20% of train (800 rows, `val_split.json`) "
         "for validation, never test. MONK-2: the ten-seed MONK-2 networks on the paper split (87-row test set; "
         "69-row validation set for early stopping)."],
        ["Models and config", "Recipients and donors are the evolved best-by-train genomes of the ten-seed runs, "
         "the same networks Experiment 2 reports (all 30 genomes byte-identical in `explaneat_dev` and `explaneat_v4`, "
         "`experiments/ch7_exp3/network_check.csv`); the parts come from an earlier explanation of each network, made "
         "before the v4 protocol used in Experiment 2. All fine-tuning is masked backprop on the "
         "genome's own weights (phantom weights held at zero), full batch, Adadelta lr 1.5, either a fixed "
         "**E = 500** epochs or early stopping (patience 50, min_delta 1e-5, at most 5,000 epochs, best weights "
         "restored)."],
        ["Graft procedure", "A donor part (its subgraph and its trained weights) is copied into the recipient, "
         "wired from the recipient's own inputs, and its exit connected to the output. **Refit** = a logistic "
         "refit of the output weights only (every other weight fixed); **ft** = the masked fine-tune above. In knockout-and-rescue (D2) a "
         "recipient feature is first switched off (KO) and an **alias** from another seed (r ≥ 0.9 with the "
         "knocked-out feature, a different representation, knockout cost ≥ 0.005) is grafted in its place. "
         "Selections were made on train and committed before any test evaluation."],
        ["Arms and controls", "Grafts: **sham** = the same graft topology with random weights, Kaiming (He) normal "
         "on each node's sparse fan-in (N(0, 2/fan_in) into ReLU units, N(0, 1/fan_in) into the output), grafted biases "
         "0, a unit dead at draw redrawn up to 10 times, 10 draws per case (seeds 1000–1009, each case's median), then "
         "refit (and ft); the earlier N(0,1) sham (one draw, seed = recipient seed) is kept as a secondary comparison. "
         "**wrong**: an explained part computing a different signal (|r| < 0.3); MONK-2 has none that qualifies. "
         "Pruning: compared with fine-tuning the unedited network for the same 500 epochs. Relearning (KO + ft, "
         "ft-only), re-initialisation (E1, E2) and protection (G) are not in the thesis (scope decision 29 Nov 2026)."],
        ["Metrics", "Test AUC and paired deltas with paired-bootstrap 95% CIs (10,000 resamples, seed 42); two-sided "
         "exact sign tests over cases (and, in the book, per recipient feature), in the thesis grids Holm-Bonferroni "
         "adjusted within each table; rescue fraction (AUC − KO) / (base − KO); functional "
         "agreement (logit or contribution r) and weight cosine against the donor or evolved weights."],
        ["Registration", "Exploratory, but every plan and amendment was committed before the runs it covers "
         "(`EXTENSIONS_PLAN.md`, `TRANSPLANT2_PLAN.md`, `RESCUE2_REINIT_PLAN.md`, `EARLY_STOPPING_PLAN.md`; "
         "`GRAFT_F_G_PLAN.md` at `1d3a403`, selections at `3c6cea7`; the Kaiming sham as amendment K to "
         "`RESCUE2_REINIT_PLAN.md` and `GRAFT_F_G_PLAN.md` at `430ccb85`, and with early stopping for D2 as amendment K-ES at `efa62f13`, 29 Nov 2026). Two choices were made after earlier results were seen: the Kaiming sham (after the N(0,1) sham results) and reporting grafting with early stopping (after both regimes were seen). D+ was added after D's results and is "
         "labelled as such. Thesis scope (29 Nov): explanation-guided pruning (B), knockout and rescue with algorithmic "
         "aliases (D2) and MONK-2 grafting (F2), both with early stopping, are in Ch 7, with the cross-seed novelty screen (C2) "
         "as context; the 500-epoch grafting results, re-initialisation (E) and species leads are not; the "
         "transplant study C, the judged arm, D/D+, F1, F3, G and H carry \"future work, not in the "
         "thesis\" banners and are quoted below only where they bear on the keep-the-weights question."],
    ],
    "results": [
        {
            "id": "e3-churn",
            "title": "Explanation-guided pruning on Churn (B)",
            "lead": ("Removing the state connections the explanations flagged as unsupported, then fine-tuning, raised "
                     "test AUC on all ten Churn networks and roughly halved their size; fine-tuning the unedited "
                     "networks for the same 500 epochs did not help."),
            "tables": [
                {
                    "caption": "Explanation-guided pruning, 10 churn100 networks (fixed E = 500)",
                    "source": "experiments/churn/repair.csv (EXTENSIONS_RESULTS.md §B); thesis table ch7-ex3-prune.tex",
                    "headers": ["Condition", "Median test AUC", "Δ vs ft-only, median [min, max]", "Networks with Δ > 0", "Connections, median"],
                    "rows": [
                        ["base", "0.886", "—", "—", "81.5"],
                        ["ft-only (E = 500)", "0.883", "—", "—", "81.5"],
                        ["**prune all state edges + ft**", "**0.895**", "**+0.0085** [+0.0017, +0.0140]", "**10/10**", "**38.5**"],
                        ["prune flagged states + ft", "0.892", "+0.0073 [+0.0022, +0.0155]", "10/10", "70.5"],
                        ["prune all state edges, no ft", "0.894", "+0.0110 [−0.0021, +0.0177]", "8/10", "38.5"],
                    ],
                    "note": "Connections are medians over ten networks (an even count, hence the halves). Under early stopping (not in the thesis (scope decision 29 Nov 2026)) pruning alone beats the unchanged base on 10/10 seeds (+0.0063, p = 0.002).",
                },
            ],
            "bullets": [
                "Reference models on the same churn test split: L2 logistic regression 0.819, explainable boosting machine 0.926. (source: experiments/benchmarks/benchmarks.csv; thesis table ch7-ex3-prune.tex)",
                "Paired comparisons (thesis table ch7-ex3-prune-paired.tex, Holm-adjusted sign tests over the ten networks): prune all + ft and prune flagged + ft each beat fine-tune only on 10/10 networks; prune all without ft beats the unedited network on 10/10. (source: experiments/churn/ch7_exp3_paired.csv)",
                "Cross-seed novelty screen (C2, algorithmic arm, context): no donor qualified for any of the 10 recipients; novelty median 0.098, maximum 0.355, against a threshold of 0.5: the churn seeds already share their useful signals, so there was little new to graft. (source: experiments/churn/transplant2_selection.csv; EXTENSIONS_RESULTS.md §C2)",
                "Early-generation recipients (F1, future work, 120 cases): graft gain rises with novelty (Spearman ρ = +0.74 [0.62, 0.82], partial ρ given generation +0.42); gain ≈0 for novelty < 0.1. (source: experiments/churn/GRAFT_F_G_RESULTS.md §F1)",
                "Transplant study C (future work): graft + refit + ft helps both recipients by about +0.013 over fine-tuning alone and beats a size-matched random graft by +0.010 to +0.012. (source: experiments/churn/EXTENSIONS_RESULTS.md §C)",
            ],
            "cards": [],
        },
        {
            "id": "e3-swap",
            "title": "Knockout and rescue: swapping in another network's realisation of the same signal (D2)",
            "lead": ("Switch off a feature, graft in the matching feature from a different network with its own trained "
                     "weights, and refit only its output weights: about 94% of what was lost comes back, and it beats the same "
                     "wiring with random (Kaiming) weights in every one of 35 cases."),
            "tables": [
                {
                    "caption": "Median test AUC over 35 alias cases, early stopping (refit on the 3,200 fit rows)",
                    "source": "experiments/churn/rescue2_es.csv and " + _K + "; thesis tables ch7-ex3-rescue.tex, ch7-ex3-rescue-paired.tex",
                    "headers": ["Condition", "Refit", "Refit + ft"],
                    "rows": [
                        ["base", "0.895", "—"], ["knockout", "0.848", "—"],
                    ] + [[name, _a("d2", q, "median over 35 cases", "es"), _a("d2", q + "_ft", "median over 35 cases", "es")] for name, q in (
                        ("knockout + alias", "alias_refit"), ("knockout + Kaiming sham", "ksham_refit"),
                        ("knockout + wrong family", "wrong_refit"), ("knockout + N(0,1) sham (secondary)", "n01sham_refit"))],
                    "note": "36 ordered alias pairs from 19 recipient features; 35 grafted (one graft collides with existing node ids).",
                },
                {
                    "caption": "Paired deltas, early stopping (median, positive/negative, unadjusted sign test; the thesis grid ch7-ex3-rescue-paired.tex is Holm-adjusted)",
                    "source": _K + " (from rescue2_es.csv and kaiming_sham_d2_es.csv)",
                    "headers": ["Δ", "Over 35 cases", "Over 19 recipient features"],
                    "rows": [[name, _d("d2", q, "over cases", "es"), _d("d2", q, "over 19 recipient features", "es")] for name, q in (
                        ("alias + refit − Kaiming sham + refit", "alias_refit - ksham_refit"),
                        ("alias + refit − wrong + refit", "alias_refit - wrong_refit"),
                        ("alias + refit − knockout", "alias_refit - ko"),
                        ("alias + refit + ft − Kaiming sham + refit + ft", "alias_refit_ft - ksham_refit_ft"),
                        ("alias + refit + ft − wrong + refit + ft", "alias_refit_ft - wrong_refit_ft"),
                        ("alias + refit − N(0,1) sham + refit (secondary)", "alias_refit - n01sham_refit"),
                        ("alias + refit + ft − N(0,1) sham + refit + ft (secondary)", "alias_refit_ft - n01sham_refit_ft"))],
                },
                {
                    "caption": "Fixed E = 500 (not in the thesis (scope decision 29 Nov 2026))",
                    "source": "experiments/churn/rescue2.csv and " + _K,
                    "headers": ["", "Refit", "Refit + ft"],
                    "rows": [[name, _a("d2", q, "median over 35 cases"), _a("d2", q + "_ft", "median over 35 cases")] for name, q in (
                        ("knockout + alias", "alias_refit"), ("knockout + Kaiming sham", "ksham_refit"),
                        ("knockout + wrong family", "wrong_refit"), ("knockout + N(0,1) sham", "n01sham_refit"))]
                    + [["alias − Kaiming sham, over 35 cases", _d("d2", "alias_refit - ksham_refit", "over cases"),
                        _d("d2", "alias_refit_ft - ksham_refit_ft", "over cases")]],
                },
                {
                    "caption": "Paired deltas with the N(0,1) sham, early stopping (secondary)",
                    "source": "experiments/churn/EXTENSIONS_RESULTS.md §D2 with early stopping",
                    "headers": ["Δ", "Over cases", "Over recipient features"],
                    "rows": [
                        ["alias + refit − N(0,1) sham + refit", "+0.019, 35/0", "+0.020, 19/0"],
                        ["alias + refit − wrong + refit", "+0.030, 32/3", "+0.032, 18/1"],
                        ["alias + refit + ft − KO + ft", "+0.019, 33/2", "+0.018, 18/1"],
                        ["alias + refit + ft − N(0,1) sham + refit + ft", "+0.010, 31/4, p < 1e-5", "+0.012, 17/2, p < 0.001"],
                        ["alias + refit + ft − wrong + refit + ft", "+0.007, 27/8, p = 0.002", "+0.005, 13/6, p = 0.17"],
                    ],
                },
            ],
            "bullets": [
                "Rescue fraction (AUC_x − KO) / (base − KO), alias, early stopping: median 0.93 with refit only, 0.94 with refit + fine-tune (fixed E = 500, not in the thesis (scope decision 29 Nov 2026): 0.94 and 0.95). (source: experiments/churn/rescue2_es.csv, rescue2.csv; thesis table ch7-ex3-rescue.tex)",
                "Kaiming sham draws (the same draws in both regimes): " + _n("d2", "draws with any redraw", "es", "count_at_1") + " of " + _n("d2", "draws with any redraw", "es", "total") + " draws needed a redraw of a dead unit (" + _n("d2", "redraws (sum over units and draws)", "es", "count_at_1") + " redraws in total); no unit was dead after the draw or the refit; " + _n("d2", "grafted units dead after the fine-tune", "es", "count_at_1") + " of " + _n("d2", "grafted units dead after the fine-tune", "es", "total") + " grafted units were dead after the early-stopped fine-tune (" + _n("d2", "grafted units dead after the fine-tune", "e500", "count_at_1") + " after 500 epochs). (source: " + _K + ")",
                "After 500 epochs of fine-tuning the alias stays ahead of the Kaiming sham in most cases but draws level with the wrong-family feature. Relearning (KO + ft) is not in the thesis (scope decision 29 Nov 2026) (alias + refit + ft − KO + ft +0.010, 30/5). (source: experiments/churn/EXTENSIONS_RESULTS.md §D2)",
                "Refit check (D2's Newton refit of the output weights against masked backprop on the same parameters): for the alias, N(0,1) sham and wrong-family refits the largest test AUC difference is 0.00085; for the 350 Kaiming sham refits it is 0.042, in refits where backprop hit its 20,000-epoch cap, and Newton has the lower train log-loss in all 350. (source: experiments/churn/REFIT_CHECK.md, refit_check_kaiming.csv)",
            ],
            "cards": [],
        },
        {
            "id": "e3-monk2",
            "title": "MONK-2: grafting the missing rule into the wrong networks (F2)",
            "lead": ("Seven of the ten MONK-2 networks never learned the full rule. Grafting the correct networks' "
                     "low-count gate and refitting its output weights lifts them from 0.767 to 0.920, while the same wiring with "
                     "random (Kaiming) weights stays at the unedited level; fine-tuning then puts all seven at test AUC ≥ 0.996."),
            "tables": [
                {
                    "caption": "Median test AUC across the 14 cases (7 recipients × 2 donor gates); the thesis reports early stopping only, the E = 500 column is not in the thesis (scope decision 29 Nov 2026)",
                    "source": _K + " (from monk2graft_es.csv, monk2graft_e500.csv, kaiming_sham_f2.csv); thesis table ch7-ex3-monk2.tex",
                    "headers": ["", "Early stopping", "E = 500"],
                    "rows": [
                        ["base", _a("f2", "base", "median over 14 cases", "es"), _a("f2", "base", "median over 14 cases", "e500")],
                        ["graft + refit", _a("f2", "graft_refit", "median over 14 cases", "es"), _a("f2", "graft_refit", "median over 14 cases", "e500")],
                        ["Kaiming sham + refit", _a("f2", "ksham_refit", "median over 14 cases", "es"), _a("f2", "ksham_refit", "median over 14 cases", "e500")],
                    ] + [[name] + [_a("f2", q, "median over 14 cases", g) + " (" + _c("f2", q, "median over 14 cases", g) + " at 1.000)" for g in ("es", "e500")]
                         for name, q in (("graft + refit + ft", "graft_refit_ft"), ("Kaiming sham + refit + ft", "ksham_refit_ft"),
                                         ("N(0,1) sham + refit + ft (secondary)", "n01sham_refit_ft"))],
                    "note": "Test set 87 rows; early-stopping validation set 69 rows. ft-only (relearning) is not in the thesis (scope decision 29 Nov 2026): median 0.710 (ES), 0.709 (E500) (source: experiments/churn/GRAFT_F_G_RESULTS.md §F2).",
                },
                {
                    "caption": "Graft − Kaiming sham (median, positive/negative, ties); the thesis reports early stopping only, the E = 500 column is not in the thesis (scope decision 29 Nov 2026)",
                    "source": _K,
                    "headers": ["Δ", "Early stopping", "E = 500"],
                    "rows": [[name] + [_d("f2", q, sc, g, p=False, ties=True) for g in ("es", "e500")] for name, q, sc in (
                        ("refit, over cases", "graft_refit - ksham_refit", "over cases"),
                        ("refit, per recipient", "graft_refit - ksham_refit", "over 7 recipients"),
                        ("refit + ft, over cases", "graft_refit_ft - ksham_refit_ft", "over cases"),
                        ("refit + ft, per recipient", "graft_refit_ft - ksham_refit_ft", "over 7 recipients"))],
                },
            ],
            "bullets": [
                "ρ(graft + refit − base, novelty) = +0.90 [0.58, 1.00]: the more of the gate the recipient lacks, the bigger the gain. (source: experiments/churn/graft_fg_summary.csv; GRAFT_F_G_RESULTS.md §F2)",
                "No wrong-family control: no part of a correct network qualifies (the only non-gate leaf with an edge to the output has train restore gain 0 and |r| ≥ 0.33 with the gate). (source: experiments/churn/monk2_wrong_family_check.csv)",
                "The N(0,1) sham recovers the rule after fine-tuning more often than the Kaiming sham: one random ReLU on the same inputs plus training is enough capacity in a 17-input Boolean problem. (source: experiments/churn/GRAFT_F_G_RESULTS.md §F2)",
                "Kaiming sham draws on MONK-2: no redraws and no dead units at any stage. (source: " + _K + ")",
            ],
            "cards": [],
        },
        {
            "id": "e3-reinit",
            "title": "Keep the weights or start again? (re-initialisation, E1 and E2): not in the thesis (scope decision 29 Nov 2026)",
            "lead": ("Redrawing the weights of a grafted feature, or of a whole evolved network, and training again "
                     "almost never lands back on the same function, and usually lands a little lower; the explained "
                     "feature is a particular weight setting, not something the wiring alone produces."),
            "tables": [
                {
                    "caption": "E1, feature level: 35 D2 cases × 10 N(0,1) re-inits of the grafted alias subgraph, then refit and fine-tune",
                    "source": "experiments/churn/EXTENSIONS_RESULTS.md §E1",
                    "headers": ["", "Fixed E = 500", "Early stopping"],
                    "rows": [
                        ["Δ test AUC vs alias-weights reference, median", "−0.002", "−0.012"],
                        ["Inits ≥ reference", "105/350", "38/350"],
                        ["Inits with Δ CI entirely below 0", "58/350", "185/350"],
                        ["Contribution r vs donor feature / pairwise", "0.20 / 0.18", "0.37 / 0.23"],
                        ["Weight cosine vs donor", "0.07", "0.07"],
                        ["Equivalent", "2/350", "2/350"],
                    ],
                    "note": "Under ES most re-inits stop early (89/350 at epoch 0) and fall short of the alias-weights reference; at fixed E = 500 the rest of the network compensates.",
                },
                {
                    "caption": "E2, network level: 10 churn100 topologies × 10 N(0,1) re-inits of every weight and bias, then masked training",
                    "source": "experiments/churn/EXTENSIONS_RESULTS.md §E2",
                    "headers": ["", "Fixed E = 500", "Fixed E = 2000", "Early stopping"],
                    "rows": [
                        ["Re-init test AUC, median", "0.867", "0.873", "0.862"],
                        ["Δ vs evolved weights, median", "−0.022", "−0.014", "−0.027"],
                        ["Inits ≥ evolved test AUC", "10/100", "21/100", "5/100"],
                        ["Δ train AUC vs evolved, median", "−0.021", "−0.011", "—"],
                        ["Logit r vs evolved / pairwise", "0.875 / 0.852", "0.879 / 0.859", "0.881 / 0.859"],
                        ["Matched-unit weight cosine vs evolved", "−0.10", "−0.11", "−0.11"],
                        ["Equivalent (r ≥ 0.99 and cosine ≥ 0.9)", "0/100", "0/100", "0/100"],
                        ["Dead hidden units (evolved: 0.05)", "0.24", "0.25", "0.25"],
                    ],
                    "note": ("The gap is also present on train and shrinks with more epochs, so the file reads it as "
                             "mainly an optimisation gap. Under ES the evolved weights stop at once (best epoch 0 for "
                             "9/10); the re-inits stop at a median of 931 epochs."),
                },
            ],
            "bullets": [
                "\"Training from scratch rarely matches the evolved network: 5–21% of inits reach the evolved test AUC, depending on the training budget.\" (source: experiments/churn/EXTENSIONS_RESULTS.md §E2)",
                "\"The structure permits the feature, but the explained feature is a specific weight setting that random starts don't rediscover.\" (source: experiments/churn/EXTENSIONS_RESULTS.md §E1)",
                "Untested causes named by the file: a quarter of units die under N(0,1) init (Spearman ≈ −0.25 with the gap, p ≈ 0.02), sparse topologies, incremental construction, topology selected together with its weights; a fan-in-scaled init rerun would separate init from topology. (source: experiments/churn/EXTENSIONS_RESULTS.md §E2)",
                "Freezing the graft for the first 25 or 100 fine-tuning epochs (G, future work) changes test AUC by ≈0 in every context: under E500 the donor weights barely move anyway (survival r 0.93–0.96). (source: experiments/churn/GRAFT_F_G_RESULTS.md §G)",
            ],
            "cards": [],
        },
        {
            "id": "e3-leads",
            "title": "Species leads: other members of the final populations, and a constructive check: not in the thesis (scope decision 29 Nov 2026)",
            "lead": ("Clustering the final Heart and churn100 populations gave 27 leads (13 newly explained); the "
                     "signal inventory found no lead missing a required signal, so the constructive check grafted "
                     "nothing, and pruning \"rare\" signals hurt."),
            "tables": [],
            "bullets": [
                "\"No grafts. Every churn100 lead already carries the required signals in its residual\"; one of 8 prune-only candidates passed validation, and its test AUC was unchanged (0.8884 → 0.8884). (source: experiments/species_leads/RESULTS.md, constructive check)",
            ],
            "cards": ["e3-5"],
        },
    ],
    "discussion": [
        ("An explanation names parts precisely enough to act on them. Pruning the state connections it flags "
         "as unsupported raises test AUC on all ten Churn networks while halving their size. Swapping in another "
         "network's realisation of a knocked-out signal, with only its output weights refit, recovers about 94% of the loss "
         "and beats the same wiring with Kaiming random weights in 35 of 35 cases; on MONK-2 the correct networks' "
         "gate, grafted and refit, lifts the wrong networks from 0.767 to 0.920 where the random-weight graft stays "
         "at the unedited level, and with fine-tuning fixes all seven."),
        ("The evidence is narrower than the claim in two ways. First, there is no arm that grafts a feature and "
         "then re-initialises it inside the recipient other than E1, and at a fixed 500 epochs E1's loss is small "
         "(−0.002) because the rest of the network compensates; the clear losses appear under early stopping, "
         "where the comparison is asymmetric (the kept weights start at a validation optimum and barely train). "
         "Second, after 500 epochs of fine-tuning, random-weight shams mostly catch up (+0.001 on churn; on MONK-2 "
         "+0.007 under ES with six ties, and the 87-row test set is small), so \"you need the weights\" holds most "
         "clearly for refit-only rescue and for budget-limited training, not as \"the optimum cannot be found "
         "again\". On churn there was little to graft at all: the seeds already share about 90% of their useful "
         "signals."),
        ("Re-initialisation (E1, E2) is not in the thesis (scope decision 29 Nov 2026); its results stay in the repository. "
         "This closes the tabular argument: models find different realisations of the same signals, and those "
         "realisations are interchangeable once their weights are kept. Experiment 4 asks whether the same "
         "explain-and-compose approach carries over to convolutional networks on images."),
    ],
    "sources": [
        "experiments/churn/EXTENSIONS_RESULTS.md (§B, §C, §C2, §D+, §D2, §E1, §E2, §F and G); plans EXTENSIONS_PLAN.md, TRANSPLANT2_PLAN.md, RESCUE2_REINIT_PLAN.md, EARLY_STOPPING_PLAN.md",
        "experiments/churn/GRAFT_F_G_RESULTS.md (§F2, §G; plan GRAFT_F_G_PLAN.md `1d3a403`, selections `3c6cea7`); CSVs monk2graft_es.csv, monk2graft_e500.csv, rescue2.csv, rescue2_es.csv, reinit_network*.csv, reinit_feature*.csv",
        "Kaiming sham (amendment K, `430ccb85`): experiments/churn/kaiming_sham_d2.csv, kaiming_sham_f2.csv, kaiming_sham_cases.csv, kaiming_sham_summary.csv (summarise_kaiming_sham.py), refit_check_kaiming.csv; tables experiments/churn/make_ch7_exp3_tables.py -> tables/ch7-ex3-{prune,rescue,monk2}.tex; number check ch7_exp3_number_check.csv",
        "experiments/species_leads/RESULTS.md (constructive check)",
        "docs/signals-and-realisations/README.md §5",
        "DB: explaneat_dev (recipients and donors are the ten-seed genomes); grafting wrote no genomes to the DB (GRAFT_F_G_RESULTS.md)",
    ],
}
