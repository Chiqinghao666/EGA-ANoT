# ANoT / EGA-ANoT Reproduction Commands

Run all commands from the repository root.

## Required Files

The repository keeps only source code and small text data. Large generated pickles are intentionally ignored by git and must be regenerated.

For `ICEWS14s`, the required input files are:

```text
data/ICEWS14s/train.txt
data/ICEWS14s/valid.txt
data/ICEWS14s/test.txt
data/ICEWS14s/entity2id.txt
data/ICEWS14s/relation2id.txt
data/ICEWS14s/stat.txt
```

The following files are generated during reproduction and are not committed:

```text
data/ICEWS14s/types.txt
data/ICEWS14s/e2types.txt
data/ICEWS14s/types_bad.txt
data/ICEWS14s/e2types_bad.txt
data/ICEWS14s/graph.pickle
data/ICEWS14s/static_model.pickle
data/ICEWS14s/temporal_model.pickle
data/ICEWS14s/conceptual_errors.pickle
data/ICEWS14s/time_errors.pickle
data/ICEWS14s/missing_errors.pickle
data/ICEWS14s/test_and_valid_triples.pickle
```

## 1. Environment

```bash
python -m pip install -r requirements.txt
```

`prefixspan` is required for the notebook-style type generation script.

## 2. Generate ICEWS14s Entity Type Files

Use the notebook-style generator for the reproduction path:

```bash
python scripts/generate_types_from_notebook.py \
  --dataset ICEWS14s \
  --k 10
```

This writes:

```text
data/ICEWS14s/types.txt
data/ICEWS14s/e2types.txt
data/ICEWS14s/types_bad.txt
data/ICEWS14s/e2types_bad.txt
```

`graph.py` can read either `types_bad/e2types_bad` or `types/e2types`.

## 3. Build Graph, Static Model, and Temporal Model

```bash
python scripts/build_temporal_model.py \
  --dataset ICEWS14s \
  --verbosity 10000 \
  --static-passes 2 \
  --temporal-passes 1
```

This writes:

```text
data/ICEWS14s/graph.pickle
data/ICEWS14s/graph_new.pickle
data/ICEWS14s/static_model.pickle
data/ICEWS14s/static_model_new.pickle
data/ICEWS14s/temporal_model.pickle
data/ICEWS14s/temporal_model_new.pickle
```

Expected ICEWS14s sanity check after model construction:

```text
temporal rule edges around 5064
explained facts around 0.767
```

## 4. Generate ICEWS14s Anomaly Files

Use the paper-reproduction ratios confirmed in our reproduction notes:

```bash
python scripts/generate_anomalies.py \
  --dataset ICEWS14s \
  --seed 42 \
  --conceptual-ratio 0.3 \
  --time-ratio 0.3 \
  --missing-ratio 0.3 \
  --time-span 200
```

This writes:

```text
data/ICEWS14s/conceptual_errors.pickle
data/ICEWS14s/conceptual_errors_new.pickle
data/ICEWS14s/time_errors.pickle
data/ICEWS14s/missing_errors.pickle
data/ICEWS14s/test_and_valid_triples.pickle
```

## 5. Evaluate Original ANoT Protocol

```bash
python scripts/evaluate_anot_valid_protocol.py \
  --dataset ICEWS14s \
  --valid-update true \
  --test-update true
```

This evaluates original ANoT with valid-threshold selection and online update.

## 6. Evaluate Rule-Graph Evidence Scoring

Smoke test:

```bash
python scripts/evaluate_rule_graph_scoring.py \
  --dataset ICEWS14s \
  --limit-times 10 \
  --limit-samples-per-kind 40 \
  --show-progress false \
  --write-rows \
  --max-evidence-rules 20
```

Full run:

```bash
python scripts/evaluate_rule_graph_scoring.py \
  --dataset ICEWS14s \
  --show-progress true \
  --write-rows \
  --max-evidence-rules 50 \
  --max-common-entities 50
```

Output is written under:

```text
rule_graph_scoring_outputs/
```

## Optional: YAGO

The same scripts also support `YAGO`; replace `ICEWS14s` with `YAGO` and use the dataset-specific defaults inside the evaluation scripts.
