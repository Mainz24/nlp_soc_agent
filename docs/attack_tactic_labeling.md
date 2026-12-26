# ATT&CK Tactic Labeling Pipeline (`events_v1_labeled`)

## Overview

The ATT&CK tactic labeling module implements requirement **R10** of the NLP SOC Agent execution plan.
It enriches normalized telemetry from `events_v1` (produced by T06/R09) with:
1. Deterministic primary **tactic** labels (14 canonical MITRE ATT&CK tactics)
2. Primary **technique** identifiers
3. **Top-K technique** lists (up to 5 techniques per event for multi-label modeling)
4. A robust **class balancing strategy** (oversampling rare tactics with jitter and undersampling dominant classes)
5. Comprehensive **coverage and balance reporting** (`label_coverage_report.json`, `label_balance_report.json`)

---

## Schema (`events_v1_labeled`)

Extends `EventsV1Schema` with three additional fields:

| Column | Type | Nullable | Description |
|---|---|---|---|
| `label_tactic` | `str` | `False` | Primary MITRE ATT&CK tactic shortname (e.g. `execution`, `persistence`) |
| `label_technique` | `str` | `False` | Primary MITRE ATT&CK technique id (e.g. `T1059.001`) |
| `label_technique_top_k` | `list[str]` | `False` | Top-K technique identifiers (max 5) |

Runtime validation is performed via `EventsV1LabeledSchema` (`pandera`).

---

## Architecture & Modules

```
src/soc_agent/labeling/
├── __init__.py             # Module exports
├── stix_loader.py          # STIX v15 bundle loader and parser
├── tactic_mapper.py        # Deterministic technique -> tactic mapping
├── top_k_techniques.py     # Top-K technique list extraction
├── class_balancer.py       # Oversampling with jitter & undersampling
├── coverage_reporter.py    # Coverage report generation and validation
└── schema_labeled.py       # Pandera EventsV1LabeledSchema definition
```

### STIX v15 Ontology Loading (`stix_loader.py`)
- Loads official MITRE Enterprise ATT&CK STIX v15 JSON bundle.
- Extracts `attack-pattern` (techniques) and `x-mitre-tactic` (tactics) objects.
- Builds deterministic bidirectional mappings:
  - `technique_to_tactics`: `technique_id -> [tactic_shortname, ...]`
  - `technique_to_tactic_ids`: `technique_id -> [TA0001, ...]`
  - `tactic_shortname_to_id`: `execution -> TA0002`

### Deterministic Labeling (`tactic_mapper.py`)
- Maps `label_technique` to primary `label_tactic` using the first canonical tactic defined in `kill_chain_phases`.
- Detects and reports unmapped techniques.

### Class Balancing Strategy (`class_balancer.py`)
- Analyzes class distribution across all 14 tactics.
- **Oversampling:** Tactics below `min_samples` (default: 100) are oversampled with deterministic UUID jitter on `event_id` to guarantee uniqueness.
- **Undersampling:** Tactics exceeding `min_samples * max_multiplier` (default: 1000) are undersampled with a fixed random seed.
- Computes inverse-frequency class weights for downstream loss functions.

### CLI Usage (`scripts/label_tactics.py`)

```bash
uv run python scripts/label_tactics.py \
    --input-parquet kaggle:mainz24/soc-dsl-parquet/events_v1/ \
    --output-dataset kaggle:mainz24/soc-dsl-parquet \
    --schema-version events_v1_labeled \
    --stix-bundle data/attack/enterprise-attack.json \
    --min-samples-per-tactic 100 \
    --balance-strategy oversample_undersample \
    --top-k 5
```
