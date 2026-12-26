"""Pandera schema definition for events_v1_labeled.

Implements R10.6: extend ``EventsV1Schema`` with deterministic primary tactic,
primary technique, and Top-K technique list columns.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

import numpy as np
import pandas as pd
import pandera as pa
from pandera.typing import Series

from soc_agent.data.schema import EventsV1Schema

os.environ["DISABLE_PANDERA_IMPORT_WARNING"] = "True"

logger = logging.getLogger("nlp_soc.labeling.schema_labeled")

# Ensure backward/forward compatibility across Pandera versions
SchemaModel = getattr(pa, "SchemaModel", pa.DataFrameModel)


class EventsV1LabeledSchema(EventsV1Schema):
    """Pandera schema model for events_v1_labeled telemetry data.

    Extends events_v1 with:
      - label_tactic: primary ATT&CK tactic short name (14 classes)
      - label_technique: primary ATT&CK technique id
      - label_technique_top_k: list of up to 5 technique ids
    """

    label_tactic: Series[str] = pa.Field(nullable=False)
    label_technique: Series[str] = pa.Field(nullable=False)
    label_technique_top_k: Series[object] = pa.Field(nullable=False)

    @pa.check("label_technique_top_k", element_wise=True)
    def _check_top_k_is_list_of_strings(cls, value: Any) -> bool:  # noqa: N805
        """Element-wise check: each value must be a list of strings."""
        if value is None:
            return True
        if isinstance(value, float) and pd.isna(value):
            return True
        if isinstance(value, (list, tuple, np.ndarray)):
            return all(isinstance(item, str) for item in value)
        return False

    class Config:
        coerce = True
        strict = True

    @classmethod
    def validate(cls, check_obj: Any, *args: Any, **kwargs: Any) -> Any:
        """Validate dataframe against events_v1_labeled with fail-fast logging."""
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
            logger.error("Schema validation failed for events_v1_labeled: %s", e)
            raise


def validate_events_v1_labeled(df: Any) -> Any:
    """Validates dataframe against EventsV1LabeledSchema."""
    return EventsV1LabeledSchema.validate(df)


def get_schema_v1_labeled_metadata() -> Dict[str, Any]:
    """Returns metadata description of events_v1_labeled schema."""
    base = {
        "schema_version": "events_v1_labeled",
        "description": (
            "Normalized Windows & Linux Sysmon telemetry schema with ATT&CK tactic "
            "and technique labels for multi-label triage."
        ),
        "columns": {
            "label_tactic": {
                "type": "string",
                "nullable": False,
                "description": "Primary MITRE ATT&CK tactic short name (one of 14 tactics)",
            },
            "label_technique": {
                "type": "string",
                "nullable": False,
                "description": "Primary MITRE ATT&CK technique identifier (e.g. T1059.001)",
            },
            "label_technique_top_k": {
                "type": "list[str]",
                "nullable": False,
                "description": "Top-K technique identifiers (max 5) for multi-label classification",
            },
        },
    }
    # Inherit base column metadata.
    from soc_agent.data.schema import get_schema_v1_metadata

    v1_cols: Any = get_schema_v1_metadata()["columns"]
    out_cols: Dict[str, Any] = dict(v1_cols)
    out_cols.update(dict(base["columns"]))  # type: ignore[arg-type]
    base["columns"] = out_cols
    return base
