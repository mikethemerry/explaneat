<!-- Reviewer notes read by make_comparison.py into COMPARISON.md, one section per label.
     Written from reading both explanations' hypotheses (compare.json). They hold no result numbers:
     every number in COMPARISON.md is read from a file by make_comparison.py. Each item is a flag for
     Mike's verification, not a ruling on which explanation is right. -->

## adult-paper-v4

**Agreements**
- Both find the same overall form: a large direct, logistic-regression-like part (hand `linear_backbone`, agent `direct_terms`) plus one non-linear capital-gain module built on the same chain of units, and a set of single-category units.
- The capital-gain readout is read the same way: one threshold over the observed data with a falling chance of a low income beyond it; both say the country flags that feed the chain block or delay it.
- The always-active single-category units (hand `bump_native_country_26`, `bump_marital_status_3`, `bump_native_country_20`, `bump_native_country_34`; agent `always_on_category_units`) are read in both as fixed per-category offsets.

**Differences in grouping (same units, different parts)**
- The hand explanation gives each single-category unit its own leaf; the agent groups them by behaviour (always active, rare hinge, dead).
- The hand `capital_gain_core` leaf holds the whole capital-gain pipeline; the agent splits it into a detector leaf (`capital_gain_encoder`) inside a composition (`capital_gain_module`) that holds the readout units, because the tool refused a leaf whose entry is another leaf's exit (agent tool note).
- The hand explanation has an `unused_inputs` leaf for the unconnected inputs; the agent's root takes them as entries with no effect.

**Disagreements to verify**
1. **Unit 5692 (protective service).** Hand `bump_occupation_11`: a category-specific offset through a rectified gate. Agent `dead_protective_service_unit`: the unit never switches on in training, so it contributes nothing and the category acts through its direct edge only. Evidence on the agent side: its activity count and the switch-off test in the hypothesis. The hand hypothesis gives no activity count.
2. **Inner knot of the capital-gain chain.** Hand: the cascade's inner knots fall below the data floor, so the chain is a single knot over the data. Agent: the detector switch turns on at a lower gain than the gain at which the prediction first moves, which happens when the readout also switches on. Both agree the prediction moves at one threshold; they differ on whether the detector's own knot lies inside the data.
3. **Output activation.** The hand root writes the output as a ReLU of the sum; the agent root uses the logistic function. The trained model applies the sigmoid (NeuralNeat parity; `check.csv` uses it), the ReLU is the genome's output gene. Classification by the sign of the score is the same either way; readings of the output as a probability differ.

## heart-paper-v4

**Agreements**
- Every hidden unit is grouped the same way: the sex / exercise-angina / fasting-sugar gate (hand `benign_profile_gate`, agent `sexExangGate`), the cholesterol hinge (`chol_threshold` / `highCholHinge`), the near-linear blood-pressure part (`restbp_chol_interaction` / `bpCholTerm`) and the vessel gate composition (`risk_aggregation_gate` / `cholCaGate`).
- Both read the blood-pressure part as a straight line on the data (both units always on) and the vessel gate as a protective bonus closed by coloured vessels and high cholesterol.

**Differences in grouping**
- The hand explanation gives the two copies of the gate unit two leaves; the agent has one leaf and places the second copy inside the vessel-gate composition.
- The agent gives the direct edges their own leaf (`directTerms`, through an identity node on the output); the hand root holds them as its linear core.

**Disagreements to verify**
1. **Who the gate opens for.** Hand: the gate activates for women without exertional angina. Agent: it is open for every patient without exercise angina, nearly closed for men and large for women, with a few women with angina and high sugar as exceptions.
2. **Fasting blood sugar.** Hand: normal fasting glucose slightly attenuates the gate. Agent: high fasting sugar opens the gate much wider for the typical man and lowers his predicted risk substantially, against clinical expectation, and the direct terms offset this over the data. Same direction, different size; the agent flags it as worth checking.
3. **Evidence base.** The hand hypotheses quote test-set ablations (for example that the vessel gate does not generalise); the agent explanation uses the training split only, by protocol, so it says nothing about generalisation. These are not contradictory, but the hand claim about the vessel gate is not tested by the agent.
4. **Output activation.** As for Adult: hand root ReLU, agent logistic; the trained model applies the sigmoid.

## monk2-paper-v4

**Agreements**
- All three leaves match on units: the at-least-three veto unit, the dead a2:3 unit and the direct-edge count score; both say the model computes the MONK-2 rule exactly over all combinations, as a count score plus a veto, the same construction.

**Differences in grouping**
- The hand explanation has a `pruned_inputs` leaf for the two inputs with no connection; the agent's root takes them as entries with no effect. The current hierarchy check reports the hand hierarchy as incomplete (this leaf sits outside the root's subgraph).

**Disagreements to verify**
1. **Output activation.** The hand root is a ReLU of the sum ("scores positive exactly when two"); the agent root is the logistic function with the prediction at probability one half. The trained model applies the sigmoid. Both give the same classification (the sign of the score).
2. **Within-attribute values.** Hand: the negative contributions of non-first values vary only a little within an attribute. Agent (worth-checking flag in its draft): a4 at 3 raises the count score relative to a4 at 2, although neither is a first value. Check whether this is the small variation the hand note allows for or a separate effect.

## churn-case-v4

The other explanation here is not a hand explanation: it is the earlier agent explanation of the churn case (`churn-case-s10`, 13 Nov 2026, authoring skill v4 with the concept-probe additions of 12 Nov, a different prompt, in explaneat_dev; `experiments/churn_case/RESULTS.md`).

**Agreements**
- Every hidden unit sits in a matching part and the two read them the same way: the light-user service-call chain, the service-call hinge from four calls, the heavy-daytime hinge read out twice, the flat-then-falling daytime-minutes term, the per-state gates and the direct linear part. Most quoted training numbers (rows acted on, churn rates, ablation AUCs) are the same in both.

**Differences in grouping**
- The earlier explanation has a `dayChargeBoost` leaf; the new one places the same two units in a composition (`day_charge_with_service_calls`) because the tool refused a leaf whose entry is another leaf's exit (agent tool note).
- The earlier explanation gives the two-state flag (Virginia, West Virginia) its own leaf; the new one puts it with the heavy-daytime hinge because one hinge unit feeds it. The earlier one has three compositions grouping service-call, daytime-use and state effects; the new one has one composition below the root.

**Disagreements to verify**
1. **Reference case.** The earlier explanation's root names its typical customer as being in state 49 (West Virginia in the probe labels), a state whose two-state flag is on, while its state leaves compare against state 0; the new one sets the state to Alabama for every probe because the default typical case switches a state gate on (agent note). Whole-model risks quoted for "the typical customer" therefore differ between and within the two for that reason, not because the model is read differently. Within the new run too: its plain-language draft (`plain_language/churn-case-v4.json`) uses the layer's typical customer, in West Virginia, while the explaining agent's probes use Alabama, so the draft's typical-customer risks and the hypotheses' differ for the same reason.
2. **Louisiana gate.** Both find the Louisiana gate raises the score; the new explanation flags that this runs against that state's lower churn rate.
