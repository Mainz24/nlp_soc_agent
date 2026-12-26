"""Pandera schema definition and validation for normalized telemetry (events_v1).

Enforces R09 schema specification with fail-fast validation.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

os.environ["DISABLE_PANDERA_IMPORT_WARNING"] = "True"

import pandas as pd
import pandera as pa
from pandera.typing import Series

logger = logging.getLogger("nlp_soc.schema")

# Ensure backward/forward compatibility across Pandera versions
SchemaModel = getattr(pa, "SchemaModel", pa.DataFrameModel)


class EventsV1Schema(pa.DataFrameModel):
    """Pandera schema model for events_v1 telemetry data.

    R09.1 Specification:
    - event_id: Unique event identifier (deterministic UUID v5)
    - ts: Timestamp of event in UTC (datetime64[ns])
    - host: Normalized hostname/computer
    - image: Normalized process image path
    - cmdline: Command line arguments
    - parent_image: Normalized parent process image path
    - hashes: Process hashes dictionary {"md5": "...", "sha256": "..."} or null
    - src_ip: Source IP (optional/nullable)
    - dst_ip: Destination IP (optional/nullable)
    - session_id: Host-session grouping key for Group K-Fold
    - label_tactic: MITRE ATT&CK tactic ID (optional/nullable)
    - label_technique: MITRE ATT&CK technique ID (optional/nullable)
    """

    event_id: Series[str]
    ts: Series[pa.DateTime]
    host: Series[str]
    image: Series[str]
    cmdline: Series[str]
    parent_image: Series[str]
    hashes: Series[object] = pa.Field(nullable=True)
    src_ip: Optional[Series[str]] = pa.Field(nullable=True)
    dst_ip: Optional[Series[str]] = pa.Field(nullable=True)
    session_id: Series[str]
    label_tactic: Optional[Series[str]] = pa.Field(nullable=True)
    label_technique: Optional[Series[str]] = pa.Field(nullable=True)
    recording_id: Optional[Series[str]] = pa.Field(nullable=True)
    event_code: Optional[Series[str]] = pa.Field(nullable=True)
    channel: Optional[Series[str]] = pa.Field(nullable=True)
    parent_process_guid: Optional[Series[str]] = pa.Field(nullable=True)

    class Config:
        coerce = True
        strict = True

    @classmethod
    def validate(cls, check_obj: Any, *args: Any, **kwargs: Any) -> Any:
        """Validates dataframe against schema with fail-fast violation logging.

        Supports both pandas and Polars DataFrames.
        """
        # Convert Polars DataFrame to pandas for validation if needed
        is_polars = hasattr(check_obj, "to_pandas")
        df_to_validate = check_obj.to_pandas() if is_polars else check_obj

        if not isinstance(df_to_validate, pd.DataFrame):
            raise TypeError(
                f"Expected pandas or polars DataFrame, got {type(check_obj)}"
            )

        try:
            validated = super().validate(df_to_validate, *args, **kwargs)
            return check_obj if is_polars else validated
        except (pa.errors.SchemaError, pa.errors.SchemaErrors) as e:
            logger.error("Schema validation failed for events_v1: %s", e)
            raise


def validate_events_v1(df: Any) -> Any:
    """Validates dataframe against EventsV1Schema, raising SchemaError on mismatch."""
    return EventsV1Schema.validate(df)


def get_schema_v1_metadata() -> Dict[str, Any]:
    """Returns metadata description of events_v1 schema for schema_v1.json."""
    return {
        "schema_version": "events_v1",
        "description": "Normalized Windows & Linux Sysmon telemetry schema for MITRE ATT&CK triage",
        "columns": {
            "event_id": {
                "type": "string",
                "nullable": False,
                "description": "Deterministic UUID v5 generated from (host, image, cmdline, ts)",
            },
            "ts": {
                "type": "datetime64[ns]",
                "nullable": False,
                "description": "Normalized timestamp in UTC",
            },
            "host": {
                "type": "string",
                "nullable": False,
                "description": "Lowercase normalized hostname with forward slashes",
            },
            "image": {
                "type": "string",
                "nullable": False,
                "description": "Lowercase normalized process executable image path",
            },
            "cmdline": {
                "type": "string",
                "nullable": False,
                "description": "Full command line invocation string",
            },
            "parent_image": {
                "type": "string",
                "nullable": False,
                "description": "Lowercase normalized parent process image path",
            },
            "hashes": {
                "type": "dict[str, str]",
                "nullable": True,
                "description": "Key-value dictionary of cryptographic image hashes (md5, sha256)",
            },
            "src_ip": {
                "type": "string",
                "nullable": True,
                "description": "Source IP address for network-related telemetry",
            },
            "dst_ip": {
                "type": "string",
                "nullable": True,
                "description": "Destination IP address for network-related telemetry",
            },
            "session_id": {
                "type": "string",
                "nullable": False,
                "description": "Composite grouping key for Stratified Group K-Fold cross-validation",
            },
            "label_tactic": {
                "type": "string",
                "nullable": True,
                "description": "MITRE ATT&CK Tactic identifier (e.g. T01..T14 or TA0001..TA0040)",
            },
            "label_technique": {
                "type": "string",
                "nullable": True,
                "description": "MITRE ATT&CK Technique identifier (e.g. T1059.001)",
            },
        },
    }
