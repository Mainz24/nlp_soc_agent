"""ATT&CK tactic labeling package for SOC DSL telemetry."""

from soc_agent.labeling.class_balancer import (
    balance_classes,
    compute_class_weights,
    generate_balance_report,
    oversample_tactic,
    save_balance_report,
    undersample_tactic,
)
from soc_agent.labeling.coverage_reporter import (
    generate_coverage_report,
    save_coverage_report,
)
from soc_agent.labeling.runner import (
    INFORMATIVE_EVENT_IDS,
    SECURITY_INFORMATIVE_EVENT_IDS,
    SYSMON_INFORMATIVE_EVENT_IDS,
    assign_benign_events,
    build_label_map,
    filter_informative_events,
    run_label_tactics,
    save_label_map,
)
from soc_agent.labeling.runner import (
    build_parser as build_labeling_parser,
)
from soc_agent.labeling.schema_labeled import (
    EventsV1LabeledSchema,
    get_schema_v1_labeled_metadata,
    validate_events_v1_labeled,
)
from soc_agent.labeling.stix_loader import (
    ATTACK_STIX_URL,
    TACTIC_MAP,
    load_attack_bundle,
    load_attack_maps,
    parse_attack_bundle,
    save_attack_bundle_cache,
)
from soc_agent.labeling.tactic_mapper import (
    KILL_CHAIN_PRIORITY,
    assert_all_tactics_covered,
    build_tactic_index,
    get_primary_tactic,
    get_unknown_techniques,
    label_tactics,
    normalize_tactic_name,
    resolve_tactic,
)
from soc_agent.labeling.top_k_techniques import (
    build_tactic_top_techniques,
    extract_top_k_techniques,
)

__all__ = [
    "ATTACK_STIX_URL",
    "EventsV1LabeledSchema",
    "INFORMATIVE_EVENT_IDS",
    "KILL_CHAIN_PRIORITY",
    "SECURITY_INFORMATIVE_EVENT_IDS",
    "SYSMON_INFORMATIVE_EVENT_IDS",
    "TACTIC_MAP",
    "assert_all_tactics_covered",
    "assign_benign_events",
    "balance_classes",
    "build_label_map",
    "build_labeling_parser",
    "build_tactic_index",
    "build_tactic_top_techniques",
    "compute_class_weights",
    "extract_top_k_techniques",
    "filter_informative_events",
    "generate_balance_report",
    "generate_coverage_report",
    "get_primary_tactic",
    "get_schema_v1_labeled_metadata",
    "get_unknown_techniques",
    "label_tactics",
    "load_attack_bundle",
    "load_attack_maps",
    "normalize_tactic_name",
    "oversample_tactic",
    "parse_attack_bundle",
    "resolve_tactic",
    "run_label_tactics",
    "save_attack_bundle_cache",
    "save_balance_report",
    "save_coverage_report",
    "save_label_map",
    "undersample_tactic",
    "validate_events_v1_labeled",
]
