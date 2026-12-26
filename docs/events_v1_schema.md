# Events V1 Schema Specification (`events_v1`)

## 1. Overview
The `events_v1` schema defines the unified, strongly typed columnar contract for normalized host and network security telemetry within the `soc-agent` NLP triage pipeline.

It serves as the ingestion and training contract across diverse telemetry producers (Windows Sysmon, Windows Event Logs / EVTX extracts, Mordor security datasets, Linux audit logs) for fine-grained MITRE ATT&CK technique classification and multi-label tactic triage.

---

## 2. Column Specification

The schema strictly enforces 12 target columns via Pandera (`EventsV1Schema`). Additional or unmapped columns (such as raw unparsed hash strings or internal ETL tokens) are rejected or discarded prior to Parquet serialization.

| Column | Data Type | Nullable | Description & Constraints |
| :--- | :--- | :--- | :--- |
| `event_id` | `string` | **No** | Deterministic UUID v5 generated using `uuid5(NAMESPACE_DNS, host \| image \| cmdline \| ts)`. Ensures idempotency across repeated ingestion runs. |
| `ts` | `datetime64[ns]` | **No** | UTC timestamp of event generation. Standardized from diverse input timestamp formats (`@timestamp`, `TimeCreated`, `UtcTime`). |
| `host` | `string` | **No** | Normalized hostname or machine identifier. Lowercase, forward-slash normalized, whitespace-trimmed (e.g., `workstation-01`). |
| `image` | `string` | **No** | Executing process binary path. Lowercase, forward-slash normalized (e.g., `c:/windows/system32/windowspowershell/v1.0/powershell.exe`). |
| `cmdline` | `string` | **No** | Full process command-line invocation arguments. Whitespace-trimmed; defaults to empty string if missing in source. |
| `parent_image` | `string` | **No** | Parent process binary path. Normalized identically to `image` (e.g., `c:/windows/explorer.exe`). |
| `hashes` | `dict[str, str]` (Object) | **Yes** | Structured key-value mapping of cryptographic process hashes with lowercase algorithm keys (e.g., `{"md5": "...", "sha256": "..."}`). Sunk chunks MUST contain this structured dictionary, dropping any raw unparsed representations (`hashes_raw`). |
| `src_ip` | `string` | **Yes** | Source IPv4/IPv6 address for network telemetry events. `NULL` if not applicable or empty. |
| `dst_ip` | `string` | **Yes** | Destination IPv4/IPv6 address for network telemetry events. `NULL` if not applicable or empty. |
| `session_id` | `string` | **No** | Host-session grouping identifier used for group cross-validation splits (e.g., `StratifiedGroupKFold`) to prevent data leakage across train/validation splits. Formatted as `{host}_{process_guid}` or fallback `{host}_session_0`. |
| `label_tactic` | `string` | **Yes** | Standard MITRE ATT&CK tactic identifier (e.g., `T01`..`T14`) mapped from technique attribution. |
| `label_technique` | `string` | **Yes** | Standard MITRE ATT&CK technique or sub-technique identifier (e.g., `T1059.001`, `T1059`). |

---

## 3. MITRE ATT&CK Mapping Semantics

The normalisation pipeline maps heterogeneous security alerts and raw telemetry tags into standardized MITRE ATT&CK tactics and techniques through relational DuckDB joins:

1. **Exact Technique Match:**
   Incoming labels (e.g., `label_technique_raw = "T1059.001"`) are first evaluated against `label_map.json`. If an exact match is found, the associated tactic (`T01`) and technique name (`PowerShell`) are assigned.

2. **Hierarchical Parent Technique Fallback:**
   If a sub-technique (e.g., `T1053.005`) is not explicitly listed in the mapping table, the pipeline splits on the period delimiter (`split_part(technique, '.', 1)`) and falls back to the parent technique (e.g., `T1053` -> `T02: Execution`).

3. **Unmapped Events:**
   Telemetry without an explicit technique tag or unmapped parent retains `NULL` for `label_technique` and `label_tactic`.

4. **Label Filtering:**
   When `--filter-unlabeled` is enabled, records where `label_tactic IS NULL` are omitted from the final training chunks, optimizing dataset density for supervised classification tasks.

---

## 4. Example Serialized Record

```json
{
  "event_id": "c8b5c562-7df8-5430-9a6b-4d8cb459832d",
  "ts": "2020-10-18T17:15:38.291000",
  "host": "wkstn01",
  "image": "c:/windows/system32/windowspowershell/v1.0/powershell.exe",
  "cmdline": "powershell.exe -enc SQBFAFgA...",
  "parent_image": "c:/windows/system32/cmd.exe",
  "hashes": {
    "md5": "7353f60b1739074eb17c5f4ddb23c23a",
    "sha256": "8f3918a0e9803d517173b069d27f884f275e7a93540a93144a275ef9c8a91343"
  },
  "src_ip": "192.168.1.105",
  "dst_ip": "10.0.0.1",
  "session_id": "wkstn01_{73b4e2f1-0000-0000-0000-000000000000}",
  "label_tactic": "T01",
  "label_technique": "T1059.001"
}
```

---

## 5. Storage Contract & Parquet Metadata
All chunked Parquet files are written using:
- **Encoding:** Apache Parquet Columnar Storage
- **Compression:** Zstandard (`compression="zstd"`)
- **Row Group Strategy:** Bounded chunk size (default: 50,000 records per chunk)
- **Directory Structure:**
  ```text
  <output_path>/
  ├── events_v1/
  │   ├── chunk_000.parquet
  │   ├── chunk_001.parquet
  │   └── ...
  ├── metadata/
  │   ├── schema_v1.json
  │   ├── label_map.json
  │   └── provenance.json
  └── README.md
  ```
