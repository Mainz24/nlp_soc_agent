"""Typed Pydantic model for events_v1 telemetry records (R11.1)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EventV1(BaseModel):
    """Strict immutable model of a single events_v1 telemetry record.

    Mirrors the Parquet schema defined in ``docs/events_v1_schema.md`` (plus
    optional ``recording_id`` from R02.1). Instances are frozen and extra rogue
    fields are rejected to guarantee deterministic downstream serialization.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(..., min_length=1)
    ts: datetime
    host: str
    image: str
    cmdline: str
    parent_image: str
    hashes: dict[str, str] | None = None
    src_ip: str | None = None
    dst_ip: str | None = None
    session_id: str
    label_tactic: str | None = None
    label_technique: str | None = None
    recording_id: str | None = None

    @field_validator("host")
    @classmethod
    def _host_lowercase(cls, value: str) -> str:
        """Normalize host to lowercase."""
        return value.lower()

    @field_validator("image", "parent_image")
    @classmethod
    def _image_slash_normalize(cls, value: str) -> str:
        """Normalize Windows backslashes to forward slashes and lowercase."""
        return value.replace("\\", "/").lower()

    @classmethod
    def from_parquet_row(cls, row: dict[str, Any]) -> "EventV1":
        """Parse a Parquet row dict into a validated ``EventV1`` instance.

        Handles pandas/Polars timestamp types, NaN/NA sentinels, and JSON-style
        dictionaries. Known pipeline auxiliary columns (``event_code``, ``channel``,
        ``parent_process_guid``, ``label_technique_top_k``, ``fold``) are stripped
        while unknown rogue fields remain forbidden.
        """
        import math

        auxiliary_pipeline_cols = {
            "event_code",
            "channel",
            "parent_process_guid",
            "label_technique_top_k",
            "fold",
            "label_id",
            "text",
        }
        data: dict[str, Any] = {
            k: v for k, v in row.items() if k not in auxiliary_pipeline_cols
        }

        # Coerce timestamps: accept datetime, pandas.Timestamp, numpy.datetime64, ISO str
        ts_raw = data.get("ts")
        if isinstance(ts_raw, datetime):
            ts = ts_raw
        elif hasattr(ts_raw, "to_pydatetime"):
            ts = ts_raw.to_pydatetime()  # type: ignore[union-attr]
        elif isinstance(ts_raw, str):
            ts = datetime.fromisoformat(ts_raw)
        elif ts_raw is None:
            raise ValueError("Missing required field 'ts'")
        else:
            import numpy as np

            ts = np.datetime64(ts_raw).astype("datetime64[ns]").astype(datetime)

        data["ts"] = ts

        nullable_string_cols = {
            "src_ip",
            "dst_ip",
            "label_tactic",
            "label_technique",
            "recording_id",
        }
        for col in nullable_string_cols:
            value = data.get(col)
            if value is None:
                continue
            if isinstance(value, float) and math.isnan(value):
                data[col] = None
            elif isinstance(value, str) and not value.strip():
                data[col] = None

        hashes = data.get("hashes")
        if isinstance(hashes, float) and math.isnan(hashes):
            data["hashes"] = None
        elif hashes is not None and not hashes:
            data["hashes"] = None

        return cls.model_validate(data)

    def __eq__(self, other: object) -> bool:  # noqa: D105
        if not isinstance(other, EventV1):
            return NotImplemented
        return (
            self.event_id == other.event_id
            and self.ts == other.ts
            and self.host == other.host
            and self.image == other.image
            and self.cmdline == other.cmdline
            and self.parent_image == other.parent_image
            and self.hashes == other.hashes
            and self.src_ip == other.src_ip
            and self.dst_ip == other.dst_ip
            and self.session_id == other.session_id
            and self.label_tactic == other.label_tactic
            and self.label_technique == other.label_technique
            and self.recording_id == other.recording_id
        )
