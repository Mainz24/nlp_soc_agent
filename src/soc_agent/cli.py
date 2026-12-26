"""CLI router and entry point for soc-agent command line operations."""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any, List, Optional, cast

import click
import pandas as pd
from omegaconf import OmegaConf
from tqdm import tqdm
from transformers import TrainingArguments

from soc_agent.baselines import run_and_log_baselines
from soc_agent.data.normalizer import normalise
from soc_agent.labeling.runner import main as run_label_tactics
from soc_agent.serialization import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_WINDOW_SIZE,
    SUPPORTED_WINDOW_SIZES,
    EventV1,
    serialize_event,
    serialize_window,
)
from soc_agent.splitting import (
    assign_folds,
    build_fold_manifest,
    export_manifest,
    verify_no_group_leakage,
)
from soc_agent.tracking import LocalJsonExperimentTracker
from soc_agent.training import (
    HFTrainerWrapper,
    apply_label_map_to_model_config,
    build_integer_fallback_label_map,
    discover_label_map_path,
    encode_labels_with_map,
    load_tactic_label_map,
    setup_tokenizer_and_model,
)

logging.basicConfig(
    level=logging.INFO,
    format="[SOC-NORMALISER] %(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("soc_agent_cli")


def load_hydra_normaliser_config(
    config_name: str = "normaliser",
    config_dir: Optional[str] = None,
) -> dict[str, Any]:
    """Loads configuration defaults from Hydra configs/data/<config_name>.yaml."""
    import hydra
    from hydra.core.global_hydra import GlobalHydra

    c_name = config_name
    if c_name.endswith(".yaml"):
        c_name = c_name[:-5]
    if not c_name.startswith("data/") and not (Path("configs") / f"{c_name}.yaml").is_file():
        if (Path("configs/data") / f"{c_name}.yaml").is_file():
            c_name = f"data/{c_name}"

    base_dir = Path(config_dir).resolve() if config_dir else Path("configs").resolve()
    try:
        GlobalHydra.instance().clear()
        with hydra.initialize_config_dir(config_dir=str(base_dir), version_base="1.3"):
            cfg = hydra.compose(config_name=c_name)
            container = OmegaConf.to_container(cfg, resolve=True)
            if isinstance(container, dict):
                if "data" in container and isinstance(container["data"], dict):
                    return cast(dict[str, Any], container["data"])
                return cast(dict[str, Any], container)
            return {}
    except Exception as e:
        logger.debug("Hydra compose failed for %s, falling back to direct load: %s", c_name, e)
        candidates = [
            base_dir / f"{c_name}.yaml",
            base_dir / "data" / f"{Path(c_name).name}.yaml",
        ]
        for candidate in candidates:
            if candidate.is_file():
                try:
                    cfg_obj = OmegaConf.load(str(candidate))
                    container = OmegaConf.to_container(cfg_obj, resolve=True)
                    if isinstance(container, dict):
                        return cast(dict[str, Any], container)
                except Exception:
                    pass
        return {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soc-agent normalise",
        description="Normalise raw telemetry into unified Parquet events_v1 schema.",
    )
    parser.add_argument(
        "subcommand",
        nargs="?",
        default=None,
        help="Subcommand name (optional, e.g. normalise)",
    )
    parser.add_argument(
        "--config-name",
        default="normaliser",
        help="Hydra config name to load defaults from (default: normaliser)",
    )
    parser.add_argument(
        "--config-dir",
        default=None,
        help="Custom configuration directory path (default: configs)",
    )
    parser.add_argument(
        "--input-source",
        default=None,
        help="Input telemetry source (e.g. kaggle:mainz24/soc-telemetry-raw or local path)",
    )
    parser.add_argument(
        "--output-dataset",
        default=None,
        help="Target Kaggle dataset slug (e.g. kaggle:mainz24/soc-dsl-parquet)",
    )
    parser.add_argument(
        "--output-path",
        default=None,
        help="Target local directory for Parquet chunks and metadata",
    )
    parser.add_argument(
        "--schema-version",
        default=None,
        help="Target schema version (default: events_v1)",
    )
    parser.add_argument(
        "--peak-memory-limit-mb",
        type=float,
        default=None,
        help="Peak RSS memory cap in MB (default: 500.0)",
    )
    parser.add_argument(
        "--validate",
        dest="validate",
        action="store_true",
        default=None,
        help="Enable Pandera runtime schema validation (default: True)",
    )
    parser.add_argument(
        "--no-validate",
        dest="validate",
        action="store_false",
        help="Disable Pandera schema validation",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Number of events per Parquet chunk (default: 50000)",
    )
    parser.add_argument(
        "--filter-unlabeled",
        dest="filter_unlabeled",
        action="store_true",
        default=None,
        help="Filter out events without label_tactic",
    )
    parser.add_argument(
        "--no-filter-unlabeled",
        dest="filter_unlabeled",
        action="store_false",
        help="Retain events without label_tactic",
    )
    return parser


def run_normalise(argv: Optional[List[str]] = None) -> int:
    args_list = list(argv) if argv is not None else sys.argv[1:]

    # Remove 'normalise' subcommand token if present
    if args_list and args_list[0] == "normalise":
        args_list = args_list[1:]

    parser = build_parser()
    args = parser.parse_args(args_list)

    # Load defaults from Hydra config
    config_name = args.config_name or "normaliser"
    config_defaults = load_hydra_normaliser_config(config_name, args.config_dir)

    # Resolution hierarchy: CLI explicit argument > Hydra config default > Fallback default
    input_source = args.input_source or config_defaults.get("input_source")
    if not input_source:
        parser.error("--input-source is required (via CLI or Hydra config)")

    output_path = args.output_path or config_defaults.get("output_path") or None
    output_dataset = (
        (args.output_dataset or None)
        if args.output_dataset is not None
        else (config_defaults.get("output_dataset") or None)
    )
    schema_version = args.schema_version or config_defaults.get("schema_version") or "events_v1"
    peak_memory_limit_mb = (
        args.peak_memory_limit_mb
        if args.peak_memory_limit_mb is not None
        else float(config_defaults.get("peak_memory_limit_mb", 500.0))
    )
    validate = args.validate if args.validate is not None else bool(config_defaults.get("validate", True))
    chunk_size = (
        args.chunk_size
        if args.chunk_size is not None
        else int(config_defaults.get("chunk_size", 50000))
    )
    filter_unlabeled = (
        args.filter_unlabeled
        if args.filter_unlabeled is not None
        else bool(config_defaults.get("filter_unlabeled", False))
    )

    logger.info("Executing normalisation pipeline (config: %s)...", config_name)
    logger.info("  Input source: %s", input_source)
    logger.info("  Output path: %s", output_path or output_dataset)
    logger.info("  Schema version: %s", schema_version)
    logger.info("  Memory limit: %.2f MB", peak_memory_limit_mb)
    logger.info("  Validation enabled: %s", validate)
    logger.info("  Filter unlabeled: %s", filter_unlabeled)

    try:
        with tqdm(total=100, desc="Normalising Telemetry", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}") as pbar:
            pbar.update(20)
            df = normalise(
                input_source=input_source,
                output_path=output_path,
                output_dataset=output_dataset,
                schema_version=schema_version,
                peak_memory_limit_mb=peak_memory_limit_mb,
                validate=validate,
                chunk_size=chunk_size,
                filter_unlabeled=filter_unlabeled,
            )
            pbar.update(80)

        logger.info("Successfully normalised %d events conforming to %s", len(df), schema_version)
        return 0
    except Exception as e:
        logger.error("Normalisation failed: %s", e, exc_info=True)
        return 1


def _load_events_from_path(path: str | Path) -> list[EventV1]:
    """Load EventV1 records from a Parquet or NDJSON file.

    Uses Polars for Parquet to avoid the pyarrow thread-pool shutdown crashes
    observed in subprocess/smoke-test environments.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Input file not found: {p}")

    suffix = p.suffix.lower()
    if suffix in (".parquet", ".pq"):
        import polars as pl

        df = pl.read_parquet(p)
        return [EventV1.from_parquet_row(row) for row in df.to_dicts()]
    if suffix in (".ndjson", ".json"):
        import polars as pl

        df = pl.read_ndjson(p)
        return [EventV1.from_parquet_row(row) for row in df.to_dicts()]

    raise ValueError(f"Unsupported input format '{suffix}' for {p}")


def _write_output(texts: list[str], output_path: Optional[str]) -> None:
    """Write serialized texts separated by '\\n---\\n' to stdout or a file."""
    payload = "\n---\n".join(texts)
    if output_path is None or output_path == "-":
        sys.stdout.write(payload)
        sys.stdout.write("\n")
    else:
        Path(output_path).write_text(payload + "\n", encoding="utf-8")


def run_serialize(argv: Optional[List[str]] = None) -> int:
    args_list = list(argv) if argv is not None else sys.argv[1:]
    if args_list and args_list[0] == "serialize":
        args_list = args_list[1:]

    parser = argparse.ArgumentParser(
        prog="soc-agent serialize",
        description="Serialize events_v1 records into deterministic text DSL.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input Parquet or NDJSON file containing events_v1 records",
    )
    parser.add_argument(
        "--mode",
        choices=["single", "window"],
        default="single",
        help="Serialization mode: one text per event or one text per window",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=DEFAULT_WINDOW_SIZE,
        help=f"Window size for window mode (default: {DEFAULT_WINDOW_SIZE})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Per-event token budget (default: {DEFAULT_MAX_TOKENS})",
    )
    parser.add_argument(
        "--output",
        default="-",
        help="Output file path ('-' for stdout, default: -)",
    )
    args = parser.parse_args(args_list)

    if args.window_size not in SUPPORTED_WINDOW_SIZES:
        parser.error(
            f"--window-size must be one of {sorted(SUPPORTED_WINDOW_SIZES)}, "
            f"got {args.window_size}"
        )

    try:
        events = _load_events_from_path(args.input)
    except Exception as e:
        logger.error("Failed to load input: %s", e, exc_info=True)
        return 1

    if args.mode == "single":
        texts = [serialize_event(e, max_tokens=args.max_tokens) for e in events]
    else:
        texts = []
        for i in range(0, len(events) - args.window_size + 1, args.window_size):
            window = events[i : i + args.window_size]
            texts.append(
                serialize_window(
                    window,
                    window_size=args.window_size,
                    max_tokens=args.max_tokens,
                )
            )

    try:
        _write_output(texts, args.output)
    except Exception as e:
        logger.error("Failed to write output: %s", e, exc_info=True)
        return 1

    return 0


def build_split_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soc-agent split",
        description=(
            "Assign stratified group K-Fold folds to events_v1_labeled Parquet."
        ),
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input Parquet file with events_v1_labeled records",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output Parquet path (default: <input>_folds.parquet)",
    )
    parser.add_argument(
        "--manifest-output",
        default=None,
        help="Fold manifest JSON path (default: <input>_fold_manifest.json)",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of folds (default: 5)",
    )
    parser.add_argument(
        "--group-by",
        default="host",
        help="Grouping strategy: host | session | composite (default: host)",
    )
    parser.add_argument(
        "--target-col",
        default="label_tactic",
        help="Target column for stratification (default: label_tactic)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic splitting (default: 42)",
    )
    parser.add_argument(
        "--shuffle",
        dest="shuffle",
        action="store_true",
        default=True,
        help="Shuffle groups before splitting (default: True)",
    )
    parser.add_argument(
        "--no-shuffle",
        dest="shuffle",
        action="store_false",
        help="Disable shuffling",
    )
    return parser


def run_split(argv: Optional[List[str]] = None) -> int:
    args_list = list(argv) if argv is not None else sys.argv[1:]

    # Remove 'split' subcommand token if present
    if args_list and args_list[0] == "split":
        args_list = args_list[1:]

    parser = build_split_parser()
    args = parser.parse_args(args_list)

    try:
        input_path = Path(args.input).resolve()
        if not input_path.is_file():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        logger.info("Loading events from %s", input_path)
        df = pd.read_parquet(input_path)
        logger.info("Loaded %d events", len(df))

        df_folds = assign_folds(
            df,
            n_splits=args.n_splits,
            group_by=args.group_by,
            target_col=args.target_col,
            seed=args.seed,
            shuffle=args.shuffle,
        )
        verify_no_group_leakage(df_folds, group_by=args.group_by)

        output_path = (
            Path(args.output)
            if args.output
            else input_path.parent / f"{input_path.stem}_folds{input_path.suffix}"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_folds.to_parquet(output_path, index=False)
        logger.info("Saved events with folds to %s", output_path)

        manifest = build_fold_manifest(
            df_folds,
            group_by=args.group_by,
            target_col=args.target_col,
            seed=args.seed,
        )
        manifest_path = (
            Path(args.manifest_output)
            if args.manifest_output
            else input_path.parent / f"{input_path.stem}_fold_manifest.json"
        )
        export_manifest(manifest, manifest_path)
        logger.info("Saved fold manifest to %s", manifest_path)

        return 0
    except Exception as e:
        logger.error("Split failed: %s", e, exc_info=True)
        return 1


@click.command(name="baselines")
@click.option(
    "--input-parquet",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Path to Parquet with columns 'text', 'tactic', 'host'.",
)
@click.option(
    "--n-splits",
    default=5,
    type=int,
    show_default=True,
    help="Number of stratified group folds.",
)
@click.option(
    "--tracker-dir",
    default="outputs",
    type=click.Path(path_type=Path),
    show_default=True,
    help="Directory where the local JSON tracker writes runs.",
)
@click.option(
    "--model",
    default="all",
    type=click.Choice(["logreg", "linearsvc", "all"]),
    show_default=True,
    help="Baseline model to train.",
)
def run_baselines(
    input_parquet: Path,
    n_splits: int,
    tracker_dir: Path,
    model: str,
) -> int:
    """Train TF-IDF classical baselines with group K-Fold CV and log metrics."""
    df = pd.read_parquet(input_parquet)

    required = {"text", "tactic", "host"}
    missing = required - set(df.columns)
    if missing:
        raise click.BadParameter(
            f"Input Parquet is missing required columns: {sorted(missing)}"
        )

    texts = df["text"].astype(str).tolist()
    labels = df["tactic"].astype(str).tolist()
    groups = df["host"].astype(str).tolist()

    models = None if model == "all" else [model]

    tracker = LocalJsonExperimentTracker(
        experiment_name="mitre_tactic_triage",
        output_dir=str(tracker_dir),
    )

    run_and_log_baselines(
        texts=texts,
        labels=labels,
        groups=groups,
        tracker=tracker,
        experiment_name="mitre_tactic_triage",
        n_splits=n_splits,
        models=models,
    )
    return 0


@click.command(name="train-transformer")
@click.option(
    "--input-parquet",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Path to labeled Parquet with 'fold' and 'label_tactic' columns.",
)
@click.option(
    "--model-name",
    required=True,
    type=str,
    help="HuggingFace model name (e.g. jackaduma/SecBERT, prajjwal1/bert-tiny).",
)
@click.option(
    "--fold",
    default=0,
    type=int,
    show_default=True,
    help="Fold to use for validation.",
)
@click.option(
    "--epochs",
    default=1,
    type=int,
    show_default=True,
    help="Number of training epochs.",
)
@click.option(
    "--batch-size",
    default=8,
    type=int,
    show_default=True,
    help="Per-device train/eval batch size.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Quick CPU dry-run: 16 examples, 2 training steps.",
)
@click.option(
    "--tracker-dir",
    default="outputs",
    type=click.Path(path_type=Path),
    show_default=True,
    help="Directory for LocalJsonExperimentTracker outputs.",
)
@click.option(
    "--label-map",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Optional path to label_map.json with fixed label2id/id2label mapping.",
)
def run_train_transformer(
    input_parquet: Path,
    model_name: str,
    fold: int,
    epochs: int,
    batch_size: int,
    dry_run: bool,
    tracker_dir: Path,
    label_map: Optional[Path] = None,
) -> int:
    """Fine-tune a HuggingFace transformer on a labeled fold split."""
    df = pd.read_parquet(input_parquet)
    if "fold" not in df.columns:
        raise click.BadParameter("Input Parquet must contain a 'fold' column")

    label_col = "label_tactic" if "label_tactic" in df.columns else "tactic"
    if label_col not in df.columns:
        raise click.BadParameter(
            "Input Parquet must contain a label column ('label_tactic' or 'tactic')"
        )

    resolved_map_path = (
        label_map if label_map is not None else discover_label_map_path(input_parquet)
    )
    if resolved_map_path is not None:
        label2id, id2label = load_tactic_label_map(resolved_map_path)
    elif pd.api.types.is_integer_dtype(df[label_col]):
        max_id = int(df[label_col].max()) if len(df) > 0 else 0
        n_cls = max(int(df[label_col].nunique()), max_id + 1)
        label2id, id2label = build_integer_fallback_label_map(n_cls)
    else:
        raise click.BadParameter(
            "String tactic labels require label_map.json (pass --label-map or place "
            "label_map.json alongside --input-parquet); dynamic category encoding is disabled."
        )

    try:
        encoded = encode_labels_with_map(df[label_col], label2id=label2id)
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc

    df = df.copy()
    df["label_int"] = encoded

    num_labels = len(label2id)
    train_df = df[df["fold"] != fold].reset_index(drop=True)
    eval_df = df[df["fold"] == fold].reset_index(drop=True)

    if dry_run:
        train_df = train_df.head(16)
        eval_df = eval_df.head(16)

    tracker = LocalJsonExperimentTracker(
        experiment_name="mitre_tactic_triage",
        output_dir=str(tracker_dir),
    )
    run_name = f"{Path(model_name).name.replace('/', '_')}-fold{fold}"
    tracker.start_run(run_name)
    tracker.log_params(
        {
            "model_name": model_name,
            "fold": fold,
            "epochs": epochs,
            "batch_size": batch_size,
            "dry_run": dry_run,
            "num_labels": num_labels,
        }
    )

    tokenizer, model = setup_tokenizer_and_model(
        model_name,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
    )

    wrapper = HFTrainerWrapper()
    train_dataset = wrapper.prepare_dataset(
        train_df,
        tokenizer,
        label_col=label_col,
        label2id=label2id,
    )
    eval_dataset = wrapper.prepare_dataset(
        eval_df,
        tokenizer,
        label_col=label_col,
        label2id=label2id,
    )

    output_dir = tracker_dir / "train_transformer" / run_name
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        max_steps=2 if dry_run else -1,
        eval_strategy="steps" if dry_run else "epoch",
        eval_steps=1 if dry_run else None,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        disable_tqdm=False,
    )

    trainer = wrapper.create_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        training_args=training_args,
        tracker=tracker,
        label2id=label2id,
        id2label=id2label,
    )

    try:
        trainer.train()
        apply_label_map_to_model_config(model, label2id=label2id, id2label=id2label)
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
    finally:
        tracker.end_run()

    return 0


def build_preflight_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soc-agent preflight",
        description="Execute 4-stage preflight dry-run pipeline and generate .preflight_passed stamp.",
    )
    parser.add_argument(
        "subcommand",
        nargs="?",
        default=None,
        help="Optional subcommand token",
    )
    parser.add_argument(
        "--stage",
        "--stages",
        dest="stage",
        default="all",
        help="Stage(s) to run: all, static, unit, data, train, or canonical stage names (default: all)",
    )
    parser.add_argument(
        "--stamp-path",
        default=".preflight_passed",
        help="Path to write/verify the .preflight_passed gatekeeper stamp (default: .preflight_passed)",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Optional repository root path for static checks and git SHA resolution",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        default=False,
        help="Only verify an existing .preflight_passed stamp without running stages",
    )
    return parser


def run_preflight_cli(argv: Optional[List[str]] = None) -> int:
    """CLI handler for `soc-agent preflight`."""
    from soc_agent.preflight import run_preflight, verify_preflight_stamp

    args_list = list(argv) if argv is not None else sys.argv[1:]
    if args_list and args_list[0] == "preflight":
        args_list = args_list[1:]

    parser = build_preflight_parser()
    args = parser.parse_args(args_list)

    if args.verify_only:
        ok, reason = verify_preflight_stamp(
            stamp_path=args.stamp_path,
            repo_root=args.repo_root,
        )
        if ok:
            logger.info("Preflight stamp verified: %s (%s)", args.stamp_path, reason)
            print(f"Preflight stamp OK: {args.stamp_path}")
            return 0
        logger.error("Preflight stamp verification failed: %s", reason)
        print(f"Preflight stamp INVALID: {reason}", file=sys.stderr)
        return 1

    try:
        stages_arg = None if args.stage == "all" else [args.stage]
        report = run_preflight(
            stages=stages_arg,
            stamp_path=args.stamp_path,
            repo_root=args.repo_root,
        )
    except Exception as exc:
        logger.error("Preflight failed with exception: %s", exc, exc_info=True)
        print(f"Preflight error: {exc}", file=sys.stderr)
        return 1

    for stage_name, stage_res in report.stages.items():
        msg = f"[{stage_name}] {stage_res.status} ({stage_res.duration:.2f}s)"
        if stage_res.error:
            msg += f" - {stage_res.error}"
        print(msg)

    print(
        f"Preflight overall status: {report.status} "
        f"(runtime={report.runtime_seconds:.2f}s, commit={report.commit_sha[:7]})"
    )
    return 0 if report.status == "PASSED" else 1


def _parse_dispatch_fold_arg(raw_val: str) -> int | str:
    cleaned = raw_val.strip().lower()
    if cleaned == "all":
        return "all"
    try:
        fold_int = int(cleaned)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid fold '{raw_val}'; expected 0..4 or 'all'"
        ) from exc
    if fold_int not in (0, 1, 2, 3, 4):
        raise argparse.ArgumentTypeError(
            f"invalid fold '{raw_val}'; expected 0..4 or 'all'"
        )
    return fold_int


def build_dispatch_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soc-agent dispatch",
        description="Dispatch cloud GPU training jobs to Kaggle/Colab enforcing preflight and 22h budget gates.",
    )
    parser.add_argument(
        "subcommand",
        nargs="?",
        default=None,
        help="Optional subcommand token",
    )
    parser.add_argument(
        "--model",
        choices=["smoke", "minilm", "secbert", "hierarchical_secbert", "cascade_secbert"],
        default="smoke",
        help="Model training target to dispatch (default: smoke)",
    )
    parser.add_argument(
        "--fold",
        type=_parse_dispatch_fold_arg,
        default=None,
        help="Optional cross-validation fold index (0..4) or 'all' for all-folds dispatch",
    )
    parser.add_argument(
        "--all-folds",
        action="store_true",
        default=False,
        help="Train all 5 folds in a single Kaggle kernel run (sets fold='all')",
    )
    parser.add_argument(
        "--min-rows",
        type=int,
        default=None,
        help="Optional minimum dataset row threshold override for kernel fail-fast guard",
    )
    parser.add_argument(
        "--compute",
        choices=["kaggle", "colab"],
        default="kaggle",
        help="Cloud compute provider (default: kaggle)",
    )
    parser.add_argument(
        "--budget-hours",
        type=float,
        default=None,
        help="Optional override for requested GPU hours",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate preflight stamp, budget, and generate kernel artifacts without network push",
    )
    parser.add_argument(
        "--check-budget",
        action="store_true",
        default=False,
        help="Print current GPU budget ledger summary and remaining hours",
    )
    parser.add_argument(
        "--stamp-path",
        default=".preflight_passed",
        help="Path to the .preflight_passed gatekeeper stamp (default: .preflight_passed)",
    )
    parser.add_argument(
        "--budget-path",
        "--ledger-path",
        dest="ledger_path",
        default="outputs/gpu_budget.json",
        help="Path to gpu_budget.json ledger (default: outputs/gpu_budget.json)",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/kaggle",
        help="Output directory for generated Kaggle kernel artifacts (default: outputs/kaggle)",
    )
    parser.add_argument(
        "--username",
        default="mainz24",
        help="Kaggle owner username slug (default: mainz24)",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Optional repository root for git HEAD SHA check",
    )
    return parser


def _print_budget_summary(summary: dict[str, Any]) -> None:
    """Print formatted table of GPU budget ledger state."""
    print("=== GPU Budget Ledger Summary (22.0h Cap) ===")
    print(f"Total Budget : {summary['total_budget_hours']:.2f} h")
    print(f"Used Hours   : {summary['used_hours']:.2f} h")
    print(f"Remaining    : {summary['remaining_hours']:.2f} h")
    print(f"Recorded Runs: {summary['runs_count']}")
    print("\nPlanned Quotas:")
    for task_key, quota_val in summary.get("planned_quotas", {}).items():
        print(f"  - {task_key:<26}: {quota_val:.2f} h")
    entries = summary.get("entries", [])
    if entries:
        print("\nRun History:")
        for idx, entry in enumerate(entries, start=1):
            print(
                f"  {idx}. [{entry.get('status', 'unknown')}] "
                f"{entry.get('task_name')} ({entry.get('kernel_id')}): "
                f"{float(entry.get('hours_spent', entry.get('actual_hours', 0.0))):.2f} h"
            )


def run_dispatch_cli(argv: Optional[List[str]] = None) -> int:
    """CLI handler for `soc-agent dispatch` (R18.4, R20.5)."""
    import os

    from soc_agent.dispatch import (
        BudgetExceededError,
        DispatchError,
        GPUBudgetLedger,
        KaggleDispatcher,
        PreflightGateError,
    )
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
        load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
    except Exception:
        pass
    if "KAGGLE_CONFIG_DIR" not in os.environ:
        kaggle_cfg_dir = Path(tempfile.gettempdir()) / "kaggle"
        os.environ["KAGGLE_CONFIG_DIR"] = str(kaggle_cfg_dir)
        kaggle_cfg_dir.mkdir(parents=True, exist_ok=True)

    args_list = list(argv) if argv is not None else sys.argv[1:]
    if args_list and args_list[0] == "dispatch":
        args_list = args_list[1:]

    parser = build_dispatch_parser()
    args = parser.parse_args(args_list)
    if args.all_folds and args.fold is not None and args.fold != "all":
        parser.error("Cannot combine --all-folds with an explicit numeric --fold")

    try:
        ledger = GPUBudgetLedger(ledger_path=args.ledger_path)
    except Exception as exc:
        logger.error("Failed to load GPU budget ledger: %s", exc)
        print(f"Budget ledger error: {exc}", file=sys.stderr)
        return 1

    if args.check_budget:
        summary = ledger.get_summary()
        _print_budget_summary(summary)
        return 0

    dispatcher = KaggleDispatcher(
        stamp_path=args.stamp_path,
        ledger_path=args.ledger_path,
        output_dir=args.output_dir,
        username=args.username,
        budget_ledger=ledger,
        repo_root=args.repo_root,
    )

    try:
        result = dispatcher.dispatch(
            model=args.model,
            compute=args.compute,
            budget_hours=args.budget_hours,
            dry_run=args.dry_run,
            output_dir=args.output_dir,
            fold="all" if args.all_folds else args.fold,
            all_folds=args.all_folds,
            min_rows=args.min_rows,
        )
    except (PreflightGateError, BudgetExceededError, DispatchError) as exc:
        logger.error("Dispatch blocked: %s", exc)
        print(f"Dispatch error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger.error("Unexpected dispatch error: %s", exc, exc_info=True)
        print(f"Unexpected dispatch error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Dispatch status: {result.status} | model={result.model} ({result.task_name}) | "
        f"compute={result.compute} | kernel={result.kernel_id}"
    )
    print(
        f"GPU Budget: requested={result.requested_hours:.2f}h | "
        f"used={result.used_hours:.2f}h | remaining={result.remaining_hours:.2f}h / 22.00h"
    )
    print(f"Artifacts directory: {result.kernel_dir}")
    print(f"  - metadata: {result.metadata_path}")
    print(f"  - script  : {result.script_path}")
    return 0


run_dispatch = run_dispatch_cli


def build_hub_push_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soc-agent hub-push",
        description="Push model checkpoints to a private Hugging Face Hub repository with fold versioning.",
    )
    parser.add_argument(
        "subcommand",
        nargs="?",
        default=None,
        help="Optional subcommand token",
    )
    parser.add_argument(
        "--checkpoint-dir",
        required=True,
        help="Local checkpoint directory path to push to HF Hub",
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target Hugging Face Hub repository slug (e.g. mainz24/secbert-soc)",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        help="Cross-validation fold index (default: 0)",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help="Optional training epoch number for commit metadata",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate local paths and generate push metadata without network calls",
    )
    return parser


def run_hub_push_cli(argv: Optional[List[str]] = None) -> int:
    """CLI handler for `soc-agent hub-push` (R19.5)."""
    import json

    from soc_agent.hub import HFHubPublisher

    args_list = list(argv) if argv is not None else sys.argv[1:]
    if args_list and args_list[0] == "hub-push":
        args_list = args_list[1:]

    parser = build_hub_push_parser()
    args = parser.parse_args(args_list)

    ckpt_path = Path(args.checkpoint_dir)
    if not ckpt_path.exists() or not ckpt_path.is_dir():
        msg = f"Checkpoint directory not found or not a directory: {ckpt_path}"
        logger.error(msg)
        print(f"Hub push error: {msg}", file=sys.stderr)
        return 1

    if not args.repo_id or "/" not in args.repo_id:
        msg = f"Invalid --repo-id '{args.repo_id}'. Expected 'owner/repo' format."
        logger.error(msg)
        print(f"Hub push error: {msg}", file=sys.stderr)
        return 1

    commit_message = (
        f"Checkpoint fold={args.fold} epoch={args.epoch}"
        if args.epoch is not None
        else f"Checkpoint fold={args.fold}"
    )
    revision = f"fold-{args.fold}"
    files = sorted(p.name for p in ckpt_path.iterdir() if p.is_file())

    metadata: dict[str, Any] = {
        "action": "hub-push",
        "status": "dry_run" if args.dry_run else "pushed",
        "checkpoint_dir": str(ckpt_path.resolve()),
        "repo_id": args.repo_id,
        "fold": args.fold,
        "revision": revision,
        "epoch": args.epoch,
        "commit_message": commit_message,
        "private": True,
        "files": files,
        "dry_run": args.dry_run,
    }

    if args.dry_run:
        print(
            f"Hub push status: dry_run | repo={args.repo_id} | "
            f"fold={args.fold} ({revision}) | epoch={args.epoch}"
        )
        print(json.dumps(metadata, indent=2))
        return 0

    try:
        publisher = HFHubPublisher()
        commit_sha = publisher.push_checkpoint(
            checkpoint_dir=ckpt_path,
            repo_id=args.repo_id,
            fold=args.fold,
            epoch=args.epoch,
            commit_message=commit_message,
        )
    except Exception as exc:
        logger.error("Hub push failed: %s", exc, exc_info=True)
        print(f"Hub push error: {exc}", file=sys.stderr)
        return 1

    metadata["commit_sha"] = commit_sha
    print(
        f"Hub push status: pushed | repo={args.repo_id} | "
        f"fold={args.fold} ({revision}) | sha={commit_sha}"
    )
    print(json.dumps(metadata, indent=2))
    return 0


run_hub_push = run_hub_push_cli


def build_hub_resolve_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soc-agent hub-resolve",
        description="Resolve and download a fold checkpoint from Hugging Face Hub for training resumption.",
    )
    parser.add_argument(
        "subcommand",
        nargs="?",
        default=None,
        help="Optional subcommand token",
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Hugging Face Hub repository slug (e.g. mainz24/secbert-soc)",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        help="Cross-validation fold index (default: 0)",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional revision/branch/commit SHA (default: fold-<fold>)",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional local cache directory for downloaded snapshot",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate arguments and generate resolution metadata without network calls",
    )
    return parser


def run_hub_resolve_cli(argv: Optional[List[str]] = None) -> int:
    """CLI handler for `soc-agent hub-resolve` (R19.5)."""
    import json

    from soc_agent.hub import resolve_checkpoint_from_hub

    args_list = list(argv) if argv is not None else sys.argv[1:]
    if args_list and args_list[0] == "hub-resolve":
        args_list = args_list[1:]

    parser = build_hub_resolve_parser()
    args = parser.parse_args(args_list)

    if not args.repo_id or "/" not in args.repo_id:
        msg = f"Invalid --repo-id '{args.repo_id}'. Expected 'owner/repo' format."
        logger.error(msg)
        print(f"Hub resolve error: {msg}", file=sys.stderr)
        return 1

    resolved_revision = args.revision if args.revision is not None else f"fold-{args.fold}"
    metadata: dict[str, Any] = {
        "action": "hub-resolve",
        "status": "dry_run" if args.dry_run else "resolved",
        "repo_id": args.repo_id,
        "fold": args.fold,
        "revision": resolved_revision,
        "cache_dir": args.cache_dir,
        "dry_run": args.dry_run,
    }

    if args.dry_run:
        print(
            f"Hub resolve status: dry_run | repo={args.repo_id} | "
            f"fold={args.fold} | revision={resolved_revision}"
        )
        print(json.dumps(metadata, indent=2))
        return 0

    try:
        local_path = resolve_checkpoint_from_hub(
            repo_id=args.repo_id,
            fold=args.fold,
            revision=resolved_revision,
            cache_dir=args.cache_dir,
        )
    except Exception as exc:
        logger.error("Hub resolve failed: %s", exc, exc_info=True)
        print(f"Hub resolve error: {exc}", file=sys.stderr)
        return 1

    metadata["local_path"] = str(local_path)
    print(
        f"Hub resolve status: resolved | repo={args.repo_id} | "
        f"fold={args.fold} | revision={resolved_revision} | path={local_path}"
    )
    print(json.dumps(metadata, indent=2))
    return 0


run_hub_resolve = run_hub_resolve_cli

def build_dataset_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soc-agent build-dataset",
        description="Build end-to-end labeled & GroupKFold-split tactics_v1.parquet corpus.",
    )
    parser.add_argument("subcommand", nargs="?", default=None)
    parser.add_argument(
        "--input-source",
        action="append",
        dest="input_sources",
        default=None,
        help="Input directory or file (may be specified multiple times)",
    )
    parser.add_argument(
        "--output-dir",
        default="data/staging/soc-dsl-parquet",
        help="Target staging directory for tactics_v1.parquet and metadata/",
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--group-by", default="host")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--download-public",
        action="store_true",
        default=False,
        help="Fetch public OTRF Mordor recordings into temporary staging when no local source is given",
    )
    parser.add_argument("--max-public-recordings", type=int, default=40)
    return parser


def run_build_dataset_cli(argv: Optional[List[str]] = None) -> int:
    """CLI handler for `soc-agent build-dataset` (R03.3)."""
    from soc_agent.data.dataset_builder import build_dataset

    args_list = list(argv) if argv is not None else sys.argv[1:]
    if args_list and args_list[0] == "build-dataset":
        args_list = args_list[1:]

    args = build_dataset_cli_parser().parse_args(args_list)
    try:
        summary = build_dataset(
            input_sources=args.input_sources,
            output_dir=args.output_dir,
            n_splits=args.n_splits,
            group_by=args.group_by,
            seed=args.seed,
            download_public=args.download_public,
            max_public_recordings=args.max_public_recordings,
        )
        print(
            f"Dataset built: {summary['parquet_path']} "
            f"({summary['total_events']} events, {summary['num_labels']} classes)"
        )
        return 0
    except Exception as exc:
        logger.error("build-dataset failed: %s", exc, exc_info=True)
        print(f"build-dataset error: {exc}", file=sys.stderr)
        return 1


_AVAILABLE_COMMANDS = (
    "normalise, label-tactics, serialize, split, build-dataset, baselines, "
    "train-transformer, preflight, dispatch, hub-push, hub-resolve"
)


def _print_usage() -> None:
    print(
        "Usage: soc-agent <command> [options]\n"
        f"Available commands: {_AVAILABLE_COMMANDS}"
    )


def main(argv: Optional[List[str]] = None) -> int:
    args = list(argv) if argv is not None else sys.argv[1:]
    if not args:
        _print_usage()
        return 1

    command = args[0]
    if command == "normalise":
        return run_normalise(args[1:])
    if command == "label-tactics":
        return int(run_label_tactics(args[1:]))
    if command == "serialize":
        return run_serialize(args[1:])
    if command == "split":
        return run_split(args[1:])
    if command == "build-dataset":
        return run_build_dataset_cli(args[1:])
    if command == "baselines":
        return int(run_baselines(args[1:], standalone_mode=False))
    if command == "train-transformer":
        return int(run_train_transformer(args[1:], standalone_mode=False))
    if command == "preflight":
        return run_preflight_cli(args[1:])
    if command == "dispatch":
        return run_dispatch_cli(args[1:])
    if command == "hub-push":
        return run_hub_push_cli(args[1:])
    if command == "hub-resolve":
        return run_hub_resolve_cli(args[1:])
    if command in ("--help", "-h"):
        _print_usage()
        return 0
    print(
        f"Unknown command: {command}\n"
        f"Available commands: {_AVAILABLE_COMMANDS}"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())


