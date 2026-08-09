# Missing Error Support Graph Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an ANoT-fair, train-facts-only Missing Support Graph that improves Missing errors by scoring whether a candidate fact is supported like a true held-out fact.

**Architecture:** Mine support patterns only from `train.txt` through the existing temporal model graph, write reusable rule files, and expose a deterministic evidence extractor. `evaluate_ca_rgs.py` loads the support rules and enables them only for `kind == "missing"`; valid remains the source of thresholds and fusion weights, while test is used only once for final metrics.

**Tech Stack:** Python, existing ANoT temporal model pickles, dataclasses, CSV/JSON outputs, NumPy/scikit-learn metrics, existing CA-RGS evaluation scripts.

---

### Task 1: Train-Only Missing Support Rule Format

**Files:**
- Create: `missing_support_rules.py`

- [ ] Define `MissingSupportRule` with atomic `context_rule`, atomic `target_rule`, `role`, gap bounds, `weight`, `source`, `scope`, and `meta`.
- [ ] Add stable rule IDs and JSON/CSV read-write helpers.
- [ ] Validate that rule direction is `out` or `in`, role is one of `pair`, `subject`, `object`, and gap bounds are non-negative.

### Task 2: Train-Facts-Only Support Mining

**Files:**
- Create: `missing_support_mining.py`
- Create: `scripts/build_missing_support_graph.py`

- [ ] Load `temporal_model.pickle`; use `temporal_model.model.graph.fact_list`, which contains train facts only.
- [ ] Extract pair, subject-history, and object-history context patterns before each train target fact.
- [ ] Estimate train-only support strength from `P(target_rule | context_pattern)` versus base `P(target_rule)`.
- [ ] Output candidate rules plus metadata explicitly stating `uses_test_facts=false`, `uses_synthetic_train_labels=false`, `rule_source=train_facts_only`.

### Task 3: Missing Evidence Extraction

**Files:**
- Create: `missing_support_evidence.py`

- [ ] Build in-memory indexes from the current detector graph for pair, subject, and object context lookup.
- [ ] Match filtered support rules against a candidate edge and return count, weighted sum, max weight, coverage, entity-history, relation-prior, and temporal-support features.
- [ ] Return zero features for missing rule paths, unseen entities, missing labels, or empty matches.

### Task 4: CA-RGS Integration

**Files:**
- Modify: `rule_graph_features.py`
- Modify: `scripts/evaluate_ca_rgs.py`

- [ ] Add Missing support feature keys to `RuleGraphEvidenceExtractor`.
- [ ] Add `--missing-support-rules-path` and `--no-missing-support` CLI options.
- [ ] Enable Missing support only when `kind == "missing"`.
- [ ] Use Missing-specific feature signs: support and Missing support are positive evidence for Missing positives; missing precursor and bad temporal gap are negative evidence.
- [ ] Keep Time/Conceptual behavior unchanged except for harmless zero-valued new columns.

### Task 5: Diagnostics and Runbook

**Files:**
- Create: `scripts/analyze_missing_support_signal.py`
- Modify: `DEV_NOTES.md`

- [ ] Print per-feature Missing AUC, positive/negative hit rates, and means from a rows CSV.
- [ ] Document fair-protocol commands for building rules, evaluating CA-RGS, and analyzing rows.
- [ ] State that valid can tune thresholds/weights, while rules are mined from train facts only.

### Task 6: Lightweight Verification

**Files:**
- No new files.

- [ ] Run Python syntax compilation only:

```bash
python -m py_compile \
  missing_support_rules.py \
  missing_support_mining.py \
  missing_support_evidence.py \
  scripts/build_missing_support_graph.py \
  scripts/analyze_missing_support_signal.py \
  scripts/evaluate_ca_rgs.py \
  rule_graph_features.py
```

- [ ] Do not run local or remote full experiments.
