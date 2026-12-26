"""Hierarchical windowed index builder, Transformer aggregator, and OOF metrics (T19).

Implements:
- R01: Deterministic, vectorized single-host sliding window index builder (`build_window_index`).
- R02: 2-layer Transformer window aggregator (`WindowAggregator`) over frozen event embeddings.
- R03: Per-K OOF metrics aggregation helper (`compute_hierarchical_oof_metrics`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from torch import nn

from soc_agent.metrics.classification import (
    DEFAULT_LOGIT_ADJUSTMENT_TAUS,
    evaluate_logit_adjustment,
)

try:
    import polars as pl
except ImportError:  # pragma: no cover
    pl = None  # type: ignore[assignment]


@dataclass(frozen=True)
class WindowIndex:
    """Vectorized sliding-window index referencing positional rows of the input frame.

    Attributes:
        win_rows: ``int32`` array of shape ``(n_windows, k)`` containing ``_orig_idx``
            values in ascending chronological window order within a single host.
        last_idx: ``int32`` array of shape ``(n_windows,)`` equal to ``win_rows[:, -1]``.
        y: ``int64`` array of shape ``(n_windows,)`` containing the target label of the
            last event in each window.
        fold: ``int64`` array of shape ``(n_windows,)`` containing the fold assignment of
            the last event in each window.
        n_input_rows: Number of rows in the input DataFrame.
        excluded_boundary_rows: Number of input rows without a full ``k``-event window
            ending at them (``n_input_rows - n_windows``).
    """

    win_rows: np.ndarray
    last_idx: np.ndarray
    y: np.ndarray
    fold: np.ndarray
    n_input_rows: int = 0
    excluded_boundary_rows: int = 0

    @property
    def n_windows(self) -> int:
        """Return total number of constructed windows."""
        return int(self.win_rows.shape[0])

    def to_dict(self) -> dict[str, Any]:
        """Return a dictionary view of the window index arrays and counts."""
        return {
            "win_rows": self.win_rows,
            "last_idx": self.last_idx,
            "y": self.y,
            "fold": self.fold,
            "n_input_rows": self.n_input_rows,
            "excluded_boundary_rows": self.excluded_boundary_rows,
        }

    def keys(self) -> tuple[str, ...]:
        """Support mapping unpacking / dict(window_index)."""
        return (
            "win_rows",
            "last_idx",
            "y",
            "fold",
            "n_input_rows",
            "excluded_boundary_rows",
        )

    def __getitem__(self, key: str) -> Any:
        try:
            return self.to_dict()[key]
        except KeyError as exc:
            raise KeyError(key) from exc

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.keys()

    def get(self, key: str, default: Any = None) -> Any:
        """Dictionary-compatible ``get`` accessor."""
        return self.to_dict().get(key, default)


def _extract_columns_for_windowing(
    df: Any,
    *,
    host_col: str,
    ts_col: str,
    label_col: str,
    fold_col: str,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate required columns/nulls and return sorted ``_orig_idx``, host codes, labels, folds."""
    required = (host_col, ts_col, label_col, fold_col)

    if pl is not None and isinstance(df, pl.DataFrame):
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"DataFrame is missing required column(s): {missing}")

        n_rows = int(df.height)
        if n_rows == 0:
            empty_i32 = np.empty((0,), dtype=np.int32)
            empty_i64 = np.empty((0,), dtype=np.int64)
            return 0, empty_i32, empty_i32, empty_i64, empty_i64

        for col_name in required:
            s = df.get_column(col_name)
            if s.null_count() > 0:
                raise ValueError(f"Column '{col_name}' contains null values.")
            if s.dtype.is_float() and bool(s.is_nan().any()):
                raise ValueError(f"Column '{col_name}' contains NaN values.")

        if df.get_column(ts_col).dtype == pl.String:
            if bool((df.get_column(ts_col).str.strip_chars() == "").any()):
                raise ValueError(f"Column '{ts_col}' contains empty timestamp strings.")

        labels = df.get_column(label_col).cast(pl.Int64).to_numpy().astype(np.int64, copy=False)
        folds = df.get_column(fold_col).cast(pl.Int64).to_numpy().astype(np.int64, copy=False)

        sort_frame = pl.DataFrame(
            {
                "_host": df.get_column(host_col).cast(pl.String),
                "_ts": df.get_column(ts_col),
                "_orig_idx": np.arange(n_rows, dtype=np.int32),
            }
        ).sort(["_host", "_ts", "_orig_idx"], maintain_order=True)

        order = sort_frame.get_column("_orig_idx").to_numpy().astype(np.int32, copy=False)
        sorted_hosts = sort_frame.get_column("_host")
        # Assign monotonic integer run IDs to contiguous sorted hosts in O(N)
        host_changed = sorted_hosts != sorted_hosts.shift(1)
        host_codes = host_changed.fill_null(True).cast(pl.Int32).cum_sum().to_numpy()
        return n_rows, order, host_codes.astype(np.int32, copy=False), labels, folds

    if isinstance(df, pd.DataFrame):
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"DataFrame is missing required column(s): {missing}")

        n_rows = int(len(df))
        if n_rows == 0:
            empty_i32 = np.empty((0,), dtype=np.int32)
            empty_i64 = np.empty((0,), dtype=np.int64)
            return 0, empty_i32, empty_i32, empty_i64, empty_i64

        for col_name in required:
            if bool(df[col_name].isna().any()):
                raise ValueError(f"Column '{col_name}' contains null/NaN/NaT values.")

        ts_series = df[ts_col]
        if pd.api.types.is_string_dtype(ts_series) or ts_series.dtype == object:
            str_ts = ts_series.astype(str).str.strip()
            if bool((str_ts == "").any()) or bool(str_ts.isin(["NaT", "nan", "None"]).any()):
                raise ValueError(f"Column '{ts_col}' contains invalid/empty timestamp strings.")

        try:
            labels = df[label_col].to_numpy(dtype=np.int64, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column '{label_col}' must be convertible to int64: {exc}") from exc

        try:
            folds = df[fold_col].to_numpy(dtype=np.int64, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column '{fold_col}' must be convertible to int64: {exc}") from exc

        orig_idx = np.arange(n_rows, dtype=np.int32)
        hosts_str = df[host_col].astype(str)

        if pl is not None:
            try:
                pl_sort = pl.DataFrame(
                    {
                        "_host": hosts_str.to_list(),
                        "_ts": pl.from_pandas(ts_series),
                        "_orig_idx": orig_idx,
                    }
                ).sort(["_host", "_ts", "_orig_idx"], maintain_order=True)
                order = pl_sort.get_column("_orig_idx").to_numpy().astype(np.int32, copy=False)
                sorted_hosts_pl = pl_sort.get_column("_host")
                host_changed = sorted_hosts_pl != sorted_hosts_pl.shift(1)
                host_codes = (
                    host_changed.fill_null(True)
                    .cast(pl.Int32)
                    .cum_sum()
                    .to_numpy()
                    .astype(np.int32, copy=False)
                )
                return n_rows, order, host_codes, labels, folds
            except Exception:
                pass

        sort_df = pd.DataFrame(
            {
                "_host": hosts_str.to_numpy(),
                "_ts": ts_series.to_numpy(),
                "_orig_idx": orig_idx,
            }
        )
        sort_df.sort_values(
            by=["_host", "_ts", "_orig_idx"],
            kind="mergesort",
            inplace=True,
        )
        order = sort_df["_orig_idx"].to_numpy(dtype=np.int32, copy=True)
        sorted_host_arr = sort_df["_host"].to_numpy()
        host_boundaries = np.empty(n_rows, dtype=np.int32)
        host_boundaries[0] = 1
        if n_rows > 1:
            host_boundaries[1:] = (sorted_host_arr[1:] != sorted_host_arr[:-1]).astype(np.int32)
        host_codes = np.cumsum(host_boundaries, dtype=np.int32)
        return n_rows, order, host_codes, labels, folds

    raise TypeError(
        f"Unsupported DataFrame type '{type(df).__name__}'; expected pandas or polars DataFrame."
    )


def build_window_index(
    df: Any,
    k: int,
    *,
    host_col: str = "host",
    ts_col: str = "ts",
    label_col: str = "label_id",
    fold_col: str = "fold",
) -> WindowIndex:
    """Build deterministic step-1 sliding window indices strictly confined within each host.

    Events are sorted deterministically by ``(host, ts, _orig_idx)`` where
    ``_orig_idx = 0..len(df)-1`` is the input positional row index. Sliding windows
    of length ``k`` (step 1) never cross host boundaries; hosts with fewer than ``k``
    events and the leading ``k - 1`` boundary events of each host are dropped.

    Args:
        df: Input ``pandas.DataFrame`` or ``polars.DataFrame``.
        k: Sliding window size (integer ``>= 1``).
        host_col: Host identifier column name.
        ts_col: Event timestamp column name (nulls/NaTs rejected).
        label_col: Integer target label column name.
        fold_col: Integer CV fold column name.

    Returns:
        :class:`WindowIndex` containing ``win_rows`` ``(n_windows, k)`` ``int32``,
        ``last_idx`` ``(n_windows,)`` ``int32``, ``y`` ``(n_windows,)`` ``int64``,
        and ``fold`` ``(n_windows,)`` ``int64``.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"Window size k must be an integer >= 1, got {k!r}.")
    win_k = int(k)

    n_rows, order, host_codes, labels, folds = _extract_columns_for_windowing(
        df,
        host_col=host_col,
        ts_col=ts_col,
        label_col=label_col,
        fold_col=fold_col,
    )

    if n_rows == 0 or n_rows < win_k:
        return WindowIndex(
            win_rows=np.empty((0, win_k), dtype=np.int32),
            last_idx=np.empty((0,), dtype=np.int32),
            y=np.empty((0,), dtype=np.int64),
            fold=np.empty((0,), dtype=np.int64),
            n_input_rows=n_rows,
            excluded_boundary_rows=n_rows,
        )

    if win_k == 1:
        valid_starts = np.arange(n_rows, dtype=np.int32)
    else:
        # Because host_codes is monotonically grouped by sorted host, a window [s, s+win_k)
        # stays within a single host iff host_codes[s] == host_codes[s + win_k - 1].
        same_host = host_codes[: n_rows - win_k + 1] == host_codes[win_k - 1 :]
        valid_starts = np.flatnonzero(same_host).astype(np.int32, copy=False)

    n_win = int(valid_starts.shape[0])
    if n_win == 0:
        return WindowIndex(
            win_rows=np.empty((0, win_k), dtype=np.int32),
            last_idx=np.empty((0,), dtype=np.int32),
            y=np.empty((0,), dtype=np.int64),
            fold=np.empty((0,), dtype=np.int64),
            n_input_rows=n_rows,
            excluded_boundary_rows=n_rows,
        )

    offsets = np.arange(win_k, dtype=np.int32)
    sorted_positions = valid_starts[:, np.newaxis] + offsets[np.newaxis, :]
    win_rows = np.asarray(order[sorted_positions], dtype=np.int32)
    last_idx = np.asarray(win_rows[:, -1], dtype=np.int32).copy()
    y = np.asarray(labels[last_idx], dtype=np.int64)
    fold = np.asarray(folds[last_idx], dtype=np.int64)

    return WindowIndex(
        win_rows=win_rows,
        last_idx=last_idx,
        y=y,
        fold=fold,
        n_input_rows=n_rows,
        excluded_boundary_rows=int(n_rows - n_win),
    )


class WindowAggregator(nn.Module):
    """2-layer Transformer temporal aggregator over frozen event embeddings (R02).

    Architecture:
        ``Linear(encoder_dim -> d_model)`` -> ``LayerNorm`` -> learned positional
        embedding (``0..K-1`` up to ``max_window``) -> ``nn.TransformerEncoder``
        (``n_layers`` with ``batch_first=True``) -> masked attention pooling
        (``Linear(d_model -> 1)`` softmax over valid positions, mean fallback) ->
        ``Linear(d_model -> num_labels)``.
    """

    def __init__(
        self,
        num_labels: int,
        encoder_dim: int = 768,
        d_model: int = 256,
        n_layers: int = 2,
        n_heads: int = 4,
        ff_dim: int = 512,
        dropout: float = 0.15,
        max_window: int = 7,
        *,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if num_labels < 2:
            raise ValueError(f"num_labels must be >= 2, got {num_labels}.")
        if encoder_dim < 1 or d_model < 1 or n_layers < 1 or n_heads < 1 or ff_dim < 1:
            raise ValueError("Aggregator dimensions and layer/head counts must be positive.")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        if max_window < 1:
            raise ValueError(f"max_window must be >= 1, got {max_window}.")

        self.num_labels = int(num_labels)
        self.encoder_dim = int(encoder_dim)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.ff_dim = int(ff_dim)
        self.dropout_rate = float(dropout)
        self.max_window = int(max_window)

        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                self._build_layers()
        else:
            self._build_layers()

    def _build_layers(self) -> None:
        self.input_proj = nn.Linear(self.encoder_dim, self.d_model)
        self.input_norm = nn.LayerNorm(self.d_model)
        self.pos_embedding = nn.Embedding(self.max_window, self.d_model)
        self.input_dropout = nn.Dropout(self.dropout_rate)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.ff_dim,
            dropout=self.dropout_rate,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.n_layers,
            norm=nn.LayerNorm(self.d_model),
            enable_nested_tensor=False,
        )
        self.attn_pool = nn.Linear(self.d_model, 1)
        self.pool_dropout = nn.Dropout(self.dropout_rate)
        self.classifier = nn.Linear(self.d_model, self.num_labels)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return total (or trainable-only) parameter count."""
        return sum(
            p.numel() for p in self.parameters() if (not trainable_only or p.requires_grad)
        )

    @property
    def num_parameters(self) -> int:
        """Total number of parameters in the aggregator."""
        return self.count_parameters(trainable_only=False)

    def forward(
        self,
        embeddings: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute window classification logits from event embeddings.

        Args:
            embeddings: Float tensor of shape ``(B, K, encoder_dim)`` with ``1 <= K <= max_window``.
            mask: Optional boolean tensor of shape ``(B, K)`` where ``True`` marks valid
                event positions and ``False`` marks padded positions. If an entire row is
                ``False``, falls back cleanly to unweighted mean pooling over all positions.

        Returns:
            Logits tensor of shape ``(B, num_labels)``.
        """
        if embeddings.ndim != 3:
            raise ValueError(
                f"Expected 3-D embeddings (B, K, {self.encoder_dim}), got shape {tuple(embeddings.shape)}."
            )
        bsz, seq_len, feat_dim = embeddings.shape
        if feat_dim != self.encoder_dim:
            raise ValueError(
                f"Expected encoder_dim={self.encoder_dim}, got {feat_dim}."
            )
        if seq_len < 1 or seq_len > self.max_window:
            raise ValueError(
                f"Window length K={seq_len} outside supported range [1, {self.max_window}]."
            )

        target_dtype = self.input_proj.weight.dtype
        x = embeddings.to(dtype=target_dtype)
        h = self.input_norm(self.input_proj(x))
        pos_ids = torch.arange(seq_len, device=h.device, dtype=torch.long)
        h = h + self.pos_embedding(pos_ids).unsqueeze(0)
        h = self.input_dropout(h)

        valid_mask: Optional[torch.Tensor] = None
        has_any_valid: Optional[torch.Tensor] = None
        key_padding_mask: Optional[torch.Tensor] = None

        if mask is not None:
            if mask.shape != (bsz, seq_len):
                raise ValueError(
                    f"Expected mask of shape {(bsz, seq_len)}, got {tuple(mask.shape)}."
                )
            valid_mask = mask.to(device=h.device, dtype=torch.bool)
            has_any_valid = valid_mask.any(dim=-1)
            # Guard against all-False rows causing NaN in MultiheadAttention softmax
            safe_valid = torch.where(
                has_any_valid.unsqueeze(-1),
                valid_mask,
                torch.ones_like(valid_mask),
            )
            key_padding_mask = ~safe_valid

        encoded = self.encoder(h, src_key_padding_mask=key_padding_mask)
        scores = self.attn_pool(encoded).squeeze(-1)  # (B, K)

        if valid_mask is not None and has_any_valid is not None:
            safe_valid = torch.where(
                has_any_valid.unsqueeze(-1),
                valid_mask,
                torch.ones_like(valid_mask),
            )
            masked_scores = scores.masked_fill(~safe_valid, float("-inf"))
            weights = torch.softmax(masked_scores, dim=-1)
            uniform_fallback = torch.full_like(weights, 1.0 / float(seq_len))
            bad_rows = (~has_any_valid) | (~torch.isfinite(weights).all(dim=-1))
            weights = torch.where(bad_rows.unsqueeze(-1), uniform_fallback, weights)
            pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        else:
            weights = torch.softmax(scores, dim=-1)
            bad_rows = ~torch.isfinite(weights).all(dim=-1)
            if bool(bad_rows.any()):
                mean_pooled = encoded.mean(dim=1)
                attn_pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
                pooled = torch.where(bad_rows.unsqueeze(-1), mean_pooled, attn_pooled)
            else:
                pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=1)

        logits: torch.Tensor = self.classifier(self.pool_dropout(pooled))
        return logits


def compute_hierarchical_oof_metrics(
    oof_df: pd.DataFrame,
    *,
    label2id: Mapping[str, int],
    window_counts: Mapping[str | int, int],
    excluded_boundary_rows: Mapping[str | int, int],
    training_history: Optional[Mapping[str | int, Mapping[str | int, Mapping[str, Any]]]] = None,
    taus: Sequence[float] = DEFAULT_LOGIT_ADJUSTMENT_TAUS,
) -> dict[str, Any]:
    """Assemble ``oof_metrics.json`` payload across all evaluated window sizes ``K`` (R03.2c).

    Args:
        oof_df: Concatenated OOF DataFrame with columns ``k``, ``fold``, ``idx``,
            ``y_true``, ``y_pred``, and ``proba``.
        label2id: Fixed ``label -> int`` dictionary.
        window_counts: Total window counts per ``K``.
        excluded_boundary_rows: Excluded boundary event counts per ``K``.
        training_history: Optional nested mapping ``{k: {fold: {"epochs_trained", "best_epoch", "val_macro_f1_best"}}}``.
        taus: Post-hoc logit adjustment temperature grid.

    Returns:
        JSON-serializable metrics dictionary matching R03 specification.
    """
    required_cols = ("k", "fold", "idx", "y_true", "y_pred", "proba")
    missing = [c for c in required_cols if c not in oof_df.columns]
    if missing:
        raise ValueError(f"Hierarchical OOF DataFrame missing required column(s): {missing}")

    norm_label2id = {str(lbl): int(idx) for lbl, idx in label2id.items()}
    id2label = {int(idx): str(lbl) for lbl, idx in norm_label2id.items()}
    sorted_label_ids = sorted(id2label.keys())

    per_k_out: dict[str, Any] = {}
    if len(oof_df) > 0:
        unique_ks = [int(v) for v in pd.unique(oof_df["k"])]
    else:
        unique_ks = [int(k_key) for k_key in window_counts.keys()]

    for win_k in unique_ks:
        k_str = str(win_k)
        sub = oof_df[oof_df["k"] == win_k]
        hist_for_k = (
            dict(training_history.get(win_k) or training_history.get(k_str) or {})
            if training_history is not None
            else {}
        )

        if len(sub) == 0:
            per_k_out[k_str] = {
                "per_fold": {},
                "pooled": {"macro_f1": 0.0, "weighted_f1": 0.0, "accuracy": 0.0, "n": 0},
                "per_class": {},
                "logit_adjust": {
                    "best_tau": float(taus[0]) if taus else 0.0,
                    "best_macro_f1": 0.0,
                    "sweep": {str(float(t)): 0.0 for t in taus},
                },
                "epochs_trained": {},
                "best_epoch": {},
                "val_macro_f1_best": {},
            }
            continue

        y_true_all = sub["y_true"].to_numpy(dtype=np.int64)
        y_pred_all = sub["y_pred"].to_numpy(dtype=np.int64)
        folds_all = sub["fold"].to_numpy(dtype=np.int64)

        per_fold_metrics: dict[str, dict[str, Any]] = {}
        epochs_trained_map: dict[str, int] = {}
        best_epoch_map: dict[str, int] = {}
        val_best_map: dict[str, float] = {}

        for fold_val in sorted(int(v) for v in np.unique(folds_all)):
            f_str = str(fold_val)
            f_mask = folds_all == fold_val
            yt_f = y_true_all[f_mask]
            yp_f = y_pred_all[f_mask]
            present = sorted(int(v) for v in np.unique(yt_f))
            fold_entry: dict[str, Any] = {
                "macro_f1": float(
                    f1_score(yt_f, yp_f, labels=present, average="macro", zero_division=0)
                ),
                "weighted_f1": float(
                    f1_score(yt_f, yp_f, average="weighted", zero_division=0)
                ),
                "accuracy": float(accuracy_score(yt_f, yp_f)),
                "n": int(yt_f.shape[0]),
            }
            f_hist = dict(hist_for_k.get(fold_val) or hist_for_k.get(f_str) or {})
            if f_hist:
                ep_tr = int(f_hist.get("epochs_trained", 0))
                b_ep = int(f_hist.get("best_epoch", 0))
                v_best = float(f_hist.get("val_macro_f1_best", fold_entry["macro_f1"]))
                fold_entry["epochs_trained"] = ep_tr
                fold_entry["best_epoch"] = b_ep
                fold_entry["val_macro_f1_best"] = v_best
                epochs_trained_map[f_str] = ep_tr
                best_epoch_map[f_str] = b_ep
                val_best_map[f_str] = v_best
            per_fold_metrics[f_str] = fold_entry

        pooled_entry = {
            "macro_f1": float(f1_score(y_true_all, y_pred_all, average="macro", zero_division=0)),
            "weighted_f1": float(
                f1_score(y_true_all, y_pred_all, average="weighted", zero_division=0)
            ),
            "accuracy": float(accuracy_score(y_true_all, y_pred_all)),
            "n": int(y_true_all.shape[0]),
        }

        eval_label_ids = (
            sorted_label_ids
            if sorted_label_ids
            else sorted(int(v) for v in set(y_true_all.tolist()) | set(y_pred_all.tolist()))
        )
        prec_arr, rec_arr, f1_arr, sup_arr = precision_recall_fscore_support(
            y_true_all,
            y_pred_all,
            labels=eval_label_ids,
            average=None,
            zero_division=0,
        )
        per_class_entry: dict[str, dict[str, Any]] = {}
        for idx_pos, cls_id in enumerate(eval_label_ids):
            cls_name = id2label.get(cls_id, str(cls_id))
            per_class_entry[cls_name] = {
                "precision": float(prec_arr[idx_pos]),
                "recall": float(rec_arr[idx_pos]),
                "f1": float(f1_arr[idx_pos]),
                "support": int(sup_arr[idx_pos]),
            }

        proba_matrix = np.vstack(
            [np.asarray(row, dtype=np.float64) for row in sub["proba"].to_list()]
        )
        la_raw = evaluate_logit_adjustment(
            y_true_all,
            proba_matrix,
            taus=taus,
            scores_are_probs=True,
        )
        logit_adjust_entry = {
            "best_tau": float(la_raw["best_tau"]),
            "best_macro_f1": float(la_raw["best_macro_f1"]),
            "sweep": {str(k_tau): float(v_f1) for k_tau, v_f1 in la_raw["per_tau"].items()},
        }

        per_k_out[k_str] = {
            "per_fold": per_fold_metrics,
            "pooled": pooled_entry,
            "per_class": per_class_entry,
            "logit_adjust": logit_adjust_entry,
            "epochs_trained": epochs_trained_map,
            "best_epoch": best_epoch_map,
            "val_macro_f1_best": val_best_map,
        }

    return {
        "per_k": per_k_out,
        "window_counts": {str(k_key): int(cnt) for k_key, cnt in window_counts.items()},
        "excluded_boundary_rows": {
            str(k_key): int(cnt) for k_key, cnt in excluded_boundary_rows.items()
        },
        "label2id": norm_label2id,
    }
