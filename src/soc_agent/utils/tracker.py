"""Serverless Hybrid MLOps Experiment Tracking Interface for NLP SOC Agent.

Provides pluggable dual-backend support: Google Cloud Vertex AI Experiments
and zero-dependency Local JSON/CSV logging.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("nlp_soc.tracker")


def get_git_commit_sha(short: bool = True) -> Optional[str]:
    """Retrieves current Git commit SHA if in a repository."""
    try:
        cmd = ["git", "rev-parse", "HEAD"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        sha = res.stdout.strip()
        return sha[:7] if short and len(sha) >= 7 else sha
    except Exception:
        return None


def sanitize_vertex_experiment_id(name: str) -> str:
    """Sanitizes an experiment name to match Vertex AI resource ID regex ``^[a-z0-9][a-z0-9-]{0,127}$``."""
    sanitized = re.sub(r"[^a-z0-9-]", "-", (name or "").lower())
    sanitized = re.sub(r"-+", "-", sanitized)
    sanitized = sanitized.lstrip("-")[:128]
    return sanitized or "default"


def build_run_name(model: str, fold: int | str, git_sha: Optional[str] = None) -> str:
    """Builds a standardized run name following the pattern: {model}-{fold}-{gitsha}."""
    sha = git_sha or get_git_commit_sha(short=True) or "dev"
    return f"{model}-{fold}-{sha}"


class BaseExperimentTracker(ABC):
    """Abstract Base Class establishing the experiment tracking contract."""

    def __init__(self, experiment_name: str, run_name: Optional[str] = None) -> None:
        self.experiment_name = experiment_name
        self._run_name = run_name
        self._is_active = False
        self._params: Dict[str, Any] = {}
        self._tags: Dict[str, str] = {}
        self._metrics_history: List[Dict[str, Any]] = []
        self._artifact_refs: Dict[str, str] = {}

    @property
    def is_active(self) -> bool:
        """Returns True if a run has been started and is not yet concluded."""
        return self._is_active

    @property
    def current_run_name(self) -> Optional[str]:
        """Returns the current run name."""
        return self._run_name

    @abstractmethod
    def start_run(
        self,
        run_name: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> BaseExperimentTracker:
        """Starts a tracking run with the given name and optional tags."""
        pass

    @abstractmethod
    def log_params(self, params: Dict[str, Any]) -> None:
        """Logs hyperparameters and configuration values."""
        pass

    def log_param(self, key: str, value: Any) -> None:
        """Logs a single hyperparameter or configuration key-value pair."""
        self.log_params({key: value})

    @abstractmethod
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Logs a dictionary of numerical scalar metrics with an optional step index."""
        pass

    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        """Logs a single numerical scalar metric."""
        self.log_metrics({key: value}, step=step)

    @abstractmethod
    def log_artifact_ref(self, name: str, uri: str) -> None:
        """Logs an external artifact URI reference (e.g., Garage S3 URI, Kaggle dataset, HF repo)."""
        pass

    @abstractmethod
    def log_artifact(self, local_file_path: str, artifact_subpath: str = "") -> None:
        """Persists a local file artifact."""
        pass

    @abstractmethod
    def log_classification_report(self, report_dict: Dict[str, Any]) -> None:
        """Logs evaluation classification report metrics (precision, recall, F1, support)."""
        pass

    @abstractmethod
    def set_tag(self, key: str, value: str) -> None:
        """Sets a categorical tag on the active run."""
        pass

    def set_tags(self, tags: Dict[str, str]) -> None:
        """Sets multiple categorical tags on the active run."""
        for k, v in tags.items():
            self.set_tag(k, v)

    @abstractmethod
    def log_model_checkpoint(
        self,
        model_name: str,
        hf_repo_id: str,
        commit_sha: str,
        s3_backup_uri: Optional[str] = None,
    ) -> None:
        """Logs model checkpoint metadata linking Hugging Face Hub and Garage S3 lineage."""
        pass

    @abstractmethod
    def end_run(self) -> None:
        """Finalizes the active experiment run and flushes all pending records."""
        pass

    def finish(self) -> None:
        """Alias for end_run()."""
        self.end_run()

    def __enter__(self) -> BaseExperimentTracker:
        if not self._is_active:
            self.start_run()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._is_active:
            self.end_run()


class LocalJsonExperimentTracker(BaseExperimentTracker):
    """Zero-dependency local file logger writing structured outputs.

    Outputs params.json, metrics.json, metrics.csv, and classification_report.json
    under the specified output directory.
    """

    def __init__(
        self,
        experiment_name: str = "mitre_tactic_triage",
        run_name: Optional[str] = None,
        output_dir: str = "outputs",
    ) -> None:
        super().__init__(experiment_name=experiment_name, run_name=run_name)
        self.output_dir = Path(output_dir)
        self.run_id: Optional[str] = None
        self.run_dir: Optional[Path] = None
        self.artifacts_dir: Optional[Path] = None

        if run_name is not None:
            self.start_run(run_name)

    def _detect_env(self) -> str:
        if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
            return "kaggle"
        if "COLAB_GPU" in os.environ:
            return "colab"
        return "vps_control_plane"

    def start_run(
        self,
        run_name: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> LocalJsonExperimentTracker:
        if run_name:
            self._run_name = run_name
        elif not self._run_name:
            self._run_name = f"run_{time.strftime('%Y%m%d_%H%M%S')}"

        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{self._run_name}_{timestamp_str}"

        # Resolve output directory
        kaggle_working = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
        if "KAGGLE_KERNEL_RUN_TYPE" in os.environ and kaggle_working.exists():
            self.run_dir = kaggle_working / "run_output" / self.run_id
        else:
            self.run_dir = self.output_dir / self.experiment_name / self.run_id

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir = self.run_dir / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        self._is_active = True
        self._params = {}
        self._metrics_history = []
        self._artifact_refs = {}
        self._tags = {"env": self._detect_env(), "status": "RUNNING"}

        if tags:
            self._tags.update(tags)

        self._persist_tags()
        logger.info("Local run started: %s (dir: %s)", self.run_id, self.run_dir)
        return self

    def _ensure_active(self) -> None:
        if not self._is_active:
            self.start_run()

    def _persist_tags(self) -> None:
        if self.run_dir:
            with open(self.run_dir / "tags.json", "w", encoding="utf-8") as f:
                json.dump(self._tags, f, indent=2)

    def set_tag(self, key: str, value: str) -> None:
        self._ensure_active()
        self._tags[key] = value
        self._persist_tags()

    def log_params(self, params: Dict[str, Any]) -> None:
        self._ensure_active()
        self._params.update(params)
        if self.run_dir:
            with open(self.run_dir / "params.json", "w", encoding="utf-8") as f:
                json.dump(self._params, f, indent=2, default=str)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        self._ensure_active()
        clean_metrics = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        entry = {
            "step": step,
            "timestamp": time.time(),
            **clean_metrics,
        }
        self._metrics_history.append(entry)

        if self.run_dir:
            # Write metrics.json
            with open(self.run_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(self._metrics_history, f, indent=2)

            # Write metrics.csv (zero-dependency using standard csv module)
            self._write_metrics_csv()

    def _write_metrics_csv(self) -> None:
        if not self.run_dir or not self._metrics_history:
            return

        # Collect union of all column headers maintaining stable order
        fieldnames: List[str] = ["step", "timestamp"]
        for entry in self._metrics_history:
            for k in entry.keys():
                if k not in fieldnames:
                    fieldnames.append(k)

        csv_path = self.run_dir / "metrics.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in self._metrics_history:
                writer.writerow(row)

    def log_artifact_ref(self, name: str, uri: str) -> None:
        self._ensure_active()
        self._artifact_refs[name] = uri
        if self.run_dir:
            with open(self.run_dir / "artifact_refs.json", "w", encoding="utf-8") as f:
                json.dump(self._artifact_refs, f, indent=2)
        # Also register in params for seamless lineage filtering
        self.log_params({f"artifact_ref_{name}": uri})

    def log_artifact(self, local_file_path: str, artifact_subpath: str = "") -> None:
        self._ensure_active()
        src = Path(local_file_path)
        if not src.exists():
            logger.warning("Local artifact not found: %s", local_file_path)
            return

        target_dir = self.artifacts_dir / artifact_subpath if self.artifacts_dir else Path(".")
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target_dir / src.name)

    def log_classification_report(self, report_dict: Dict[str, Any]) -> None:
        self._ensure_active()
        if self.run_dir:
            with open(self.run_dir / "classification_report.json", "w", encoding="utf-8") as f:
                json.dump(report_dict, f, indent=2)

        # Log headline macro and weighted metrics as scalars
        macro_metrics: Dict[str, float] = {}
        for top_key in ["macro avg", "weighted avg"]:
            if top_key in report_dict and isinstance(report_dict[top_key], dict):
                prefix = top_key.replace(" ", "_")
                for m_k, m_v in report_dict[top_key].items():
                    if isinstance(m_v, (int, float)):
                        macro_metrics[f"eval/{prefix}_{m_k}"] = float(m_v)

        if macro_metrics:
            self.log_metrics(macro_metrics)

    def log_model_checkpoint(
        self,
        model_name: str,
        hf_repo_id: str,
        commit_sha: str,
        s3_backup_uri: Optional[str] = None,
    ) -> None:
        self._ensure_active()
        checkpoint_meta = {
            "model_name": model_name,
            "hf_repo_id": hf_repo_id,
            "hf_commit_sha": commit_sha,
            "s3_backup_uri": s3_backup_uri,
            "timestamp": time.time(),
        }
        if self.run_dir:
            with open(self.run_dir / "model_lineage.json", "w", encoding="utf-8") as f:
                json.dump(checkpoint_meta, f, indent=2)

        # Also log as params
        self.log_params(
            {
                "model_name": model_name,
                "hf_repo_id": hf_repo_id,
                "hf_commit_sha": commit_sha,
                **({"s3_backup_uri": s3_backup_uri} if s3_backup_uri else {}),
            }
        )

    def export_latex_table(self) -> str:
        """Compiles evaluation metrics into an Overleaf-ready LaTeX table."""
        if not self.run_dir:
            return "% No run directory initialized."

        report_file = self.run_dir / "classification_report.json"
        if not report_file.exists():
            return "% No classification report found to generate LaTeX table."

        with open(report_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        rows = []
        for tactic, vals in data.items():
            if isinstance(vals, dict) and "f1-score" in vals:
                p = vals.get("precision", 0.0)
                r = vals.get("recall", 0.0)
                f1 = vals.get("f1-score", 0.0)
                sup = vals.get("support", 0)
                rows.append(f"  {tactic} & {p:.3f} & {r:.3f} & \\textbf{{{f1:.3f}}} & {sup} \\\\")

        latex = [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\small",
            "\\begin{tabular}{lcccc}",
            "\\hline",
            "\\textbf{MITRE ATT\\&CK Tactic} & \\textbf{Prec} & \\textbf{Rec} & \\textbf{F1} & \\textbf{Support} \\\\",
            "\\hline",
            *rows,
            "\\hline",
            "\\end{tabular}",
            f"\\caption{{Evaluation results for {self.current_run_name} (Tactic Level).}}",
            f"\\label{{tab:results_{self.current_run_name}}}",
            "\\end{table}",
        ]
        table_str = "\n".join(latex)
        with open(self.run_dir / "table_results.tex", "w", encoding="utf-8") as f:
            f.write(table_str)
        return table_str

    def end_run(self) -> None:
        if not self._is_active:
            return
        self.set_tag("status", "COMPLETED")
        self.export_latex_table()
        self._is_active = False
        logger.info("Local run %s finalized. Output in %s", self.run_id, self.run_dir)


class VertexAIExperimentTracker(BaseExperimentTracker):
    """Serverless remote tracking backend using Google Cloud Vertex AI Experiments.

    Writes directly to Vertex ML Metadata via the google-cloud-aiplatform SDK.
    Experiment created lazily in us-central1 (or specified location).
    """

    def __init__(
        self,
        experiment_name: str = "mitre_tactic_triage",
        run_name: Optional[str] = None,
        project_id: Optional[str] = None,
        location: str = "us-central1",
        credentials_json: Optional[str] = None,
        aiplatform_module: Optional[Any] = None,
    ) -> None:
        super().__init__(experiment_name=experiment_name, run_name=run_name)
        self.project_id = project_id or os.getenv("GCP_PROJECT_ID") or os.getenv("GCP_PROJECT")
        self.location = location
        self.credentials_json = credentials_json
        self._aiplatform = aiplatform_module
        self._client_initialized = False

        if run_name is not None:
            self.start_run(run_name)

    def _resolve_aiplatform(self) -> Any:
        if self._aiplatform is not None:
            return self._aiplatform
        try:
            from google.cloud import aiplatform

            self._aiplatform = aiplatform
            return self._aiplatform
        except ImportError as e:
            raise ImportError(
                "google-cloud-aiplatform is required for VertexAIExperimentTracker. "
                "Install it via `uv pip install google-cloud-aiplatform`."
            ) from e

    def _resolve_credentials(self) -> Optional[Any]:
        sa_raw = self.credentials_json or os.getenv("GCP_SA_KEY_JSON")
        if not sa_raw and "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
            try:
                from kaggle_secrets import UserSecretsClient

                secrets_client = UserSecretsClient()
                try:
                    sa_raw = secrets_client.get_secret("GCP_SA_KEY_JSON")
                except Exception:
                    sa_raw = secrets_client.get_secret("GCP_SA_KEY")
            except Exception as e:
                logger.warning(
                    "Could not load GCP_SA_KEY_JSON (or legacy GCP_SA_KEY) from Kaggle Secrets: %s",
                    e,
                )

        if sa_raw:
            try:
                from google.oauth2 import service_account

                sa_info = json.loads(sa_raw)
                creds = service_account.Credentials.from_service_account_info(
                    sa_info,
                    scopes=["https://www.googleapis.com/auth/cloud-platform"],
                )
                if not self.project_id:
                    self.project_id = sa_info.get("project_id")
                return creds
            except Exception as e:
                logger.error("Failed to parse Service Account JSON: %s", e)
        return None

    def _init_vertex(self) -> None:
        if self._client_initialized:
            return

        aiplatform = self._resolve_aiplatform()
        creds = self._resolve_credentials()

        aiplatform.init(
            project=self.project_id,
            location=self.location,
            experiment=sanitize_vertex_experiment_id(self.experiment_name),
            credentials=creds,
        )
        self._client_initialized = True

    def start_run(
        self,
        run_name: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> VertexAIExperimentTracker:
        if run_name:
            self._run_name = run_name
        elif not self._run_name:
            timestamp_str = time.strftime("%Y%m%d-%H%M%S")
            self._run_name = f"run-{timestamp_str}"

        self._init_vertex()
        aiplatform = self._resolve_aiplatform()
        try:
            aiplatform.start_run(run=self._run_name)
        except Exception as e:
            if "already exists" in str(e).lower() or "409" in str(e):
                aiplatform.start_run(run=self._run_name, resume=True)
            else:
                raise
        self._is_active = True

        self.set_tag("orchestrator", "kaggle_headless")
        if tags:
            self.set_tags(tags)

        logger.info(
            "Vertex AI Experiment Run initialized: %s / %s",
            self.experiment_name,
            self._run_name,
        )
        return self

    def _ensure_active(self) -> None:
        if not self._is_active:
            self.start_run()

    def set_tag(self, key: str, value: str) -> None:
        self._ensure_active()
        self._tags[key] = value
        self.log_params({f"tag_{key}": value})

    def log_params(self, params: Dict[str, Any]) -> None:
        self._ensure_active()
        self._params.update(params)
        clean_params = {k: str(v) if isinstance(v, (list, dict)) else v for k, v in params.items()}
        aiplatform = self._resolve_aiplatform()
        aiplatform.log_params(clean_params)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        self._ensure_active()
        clean_metrics = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        entry = {
            "step": step,
            "timestamp": time.time(),
            **clean_metrics,
        }
        self._metrics_history.append(entry)

        aiplatform = self._resolve_aiplatform()
        if step is not None:
            try:
                aiplatform.log_time_series_metrics(clean_metrics, step=step)
            except Exception:
                aiplatform.log_metrics(clean_metrics)
        else:
            aiplatform.log_metrics(clean_metrics)

    def log_artifact_ref(self, name: str, uri: str) -> None:
        self._ensure_active()
        self._artifact_refs[name] = uri
        self.log_params({f"artifact_ref_{name}": uri})

    def log_artifact(self, local_file_path: str, artifact_subpath: str = "") -> None:
        self._ensure_active()
        p = Path(local_file_path)
        if p.exists() and p.stat().st_size < 100_000:
            try:
                content = p.read_text(encoding="utf-8")
                self.log_params({f"artifact_{p.stem}": content[:500]})
            except Exception:
                pass

    def log_classification_report(self, report_dict: Dict[str, Any]) -> None:
        self._ensure_active()
        macro_metrics: Dict[str, float] = {}
        for top_key in ["macro avg", "weighted avg"]:
            if top_key in report_dict and isinstance(report_dict[top_key], dict):
                prefix = top_key.replace(" ", "_")
                for m_k, m_v in report_dict[top_key].items():
                    if isinstance(m_v, (int, float)):
                        macro_metrics[f"eval/{prefix}_{m_k}"] = float(m_v)

        if macro_metrics:
            self.log_metrics(macro_metrics)

        tactic_f1s: Dict[str, Any] = {}
        for tactic, scores in report_dict.items():
            if isinstance(scores, dict) and "f1-score" in scores:
                tactic_f1s[f"f1_{tactic}"] = round(float(scores["f1-score"]), 4)

        if tactic_f1s:
            self.log_params(tactic_f1s)

    def log_model_checkpoint(
        self,
        model_name: str,
        hf_repo_id: str,
        commit_sha: str,
        s3_backup_uri: Optional[str] = None,
    ) -> None:
        self._ensure_active()
        lineage_meta = {
            "model_name": model_name,
            "hf_repo_id": hf_repo_id,
            "hf_commit_sha": commit_sha,
        }
        if s3_backup_uri:
            lineage_meta["s3_backup_uri"] = s3_backup_uri
        self.log_params(lineage_meta)
        logger.info("Logged model lineage into Vertex AI: HF %s @ %s", hf_repo_id, commit_sha)

    def end_run(self) -> None:
        if not self._is_active:
            return
        aiplatform = self._resolve_aiplatform()
        aiplatform.end_run()
        self._is_active = False
        logger.info("Vertex AI Experiment Run %s finalized successfully.", self._run_name)


def get_tracker(
    backend: str = "local_json",
    experiment_name: str = "mitre_tactic_triage",
    run_name: Optional[str] = None,
    output_dir: str = "outputs",
    project_id: Optional[str] = None,
    location: str = "us-central1",
    credentials_json: Optional[str] = None,
    **kwargs: Any,
) -> BaseExperimentTracker:
    """Factory creating appropriate tracker based on environment and requested backend."""
    if backend == "vertex_ai":
        try:
            return VertexAIExperimentTracker(
                experiment_name=experiment_name,
                run_name=run_name,
                project_id=project_id,
                location=location,
                credentials_json=credentials_json,
            )
        except Exception as e:
            logger.warning(
                "Failed to initialize VertexAIExperimentTracker: %s. Falling back to LocalJson.",
                e,
            )
            return LocalJsonExperimentTracker(
                experiment_name=experiment_name,
                run_name=run_name,
                output_dir=output_dir,
            )

    return LocalJsonExperimentTracker(
        experiment_name=experiment_name,
        run_name=run_name,
        output_dir=output_dir,
    )
