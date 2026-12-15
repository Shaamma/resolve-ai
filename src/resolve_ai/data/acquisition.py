"""Reproducible acquisition of the raw ticket dataset from the Hugging Face Hub.

Layout written for a dataset ``owner/name`` at commit ``<sha>``::

    data/raw/owner__name/
    ├── latest_revision.txt       # SHA of the most recent successful download
    └── <sha>/
        ├── source/               # original repository files, byte-for-byte
        ├── <split>.parquet       # each split exactly as loaded by `datasets`
        └── metadata.json         # source, revision, date, schema, counts, checksums

Run from the repository root::

    uv run resolve-ai-download                    # uses configs/data.toml
    uv run resolve-ai-download --revision <sha>   # pin an exact commit
    uv run resolve-ai-download --force            # re-download even if present
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import re
import shutil
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_DATASET_ID = "Tobi-Bueck/customer-support-tickets"
DEFAULT_REVISION = "main"
DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_CONFIG_PATH = Path("configs/data.toml")
METADATA_FILENAME = "metadata.json"
LATEST_POINTER_FILENAME = "latest_revision.txt"
SOURCE_DIRNAME = "source"
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class DatasetAcquisitionError(RuntimeError):
    """Raised when the dataset cannot be downloaded, verified or saved."""


@dataclass(frozen=True)
class AcquisitionConfig:
    """Settings for one acquisition run."""

    dataset_id: str = DEFAULT_DATASET_ID
    revision: str = DEFAULT_REVISION
    raw_dir: Path = DEFAULT_RAW_DIR
    expected_splits: tuple[str, ...] = ("train",)
    force: bool = False
    verify_checksums: bool = False

    @property
    def dataset_dir(self) -> Path:
        """Directory holding every downloaded revision of this dataset."""
        return self.raw_dir / self.dataset_id.replace("/", "__")


@dataclass(frozen=True)
class AcquisitionResult:
    """Outcome of an acquisition run."""

    revision: str
    output_dir: Path
    metadata: dict[str, Any] = field(repr=False)
    downloaded: bool

    @property
    def split_paths(self) -> dict[str, Path]:
        return {name: self.output_dir / f"{name}.parquet" for name in self.metadata["splits"]}


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------


def acquire_dataset(config: AcquisitionConfig) -> AcquisitionResult:
    """Download the dataset at a fixed revision, or reuse a complete local copy."""
    _validate_config(config)

    # A full commit SHA can be checked locally, so a complete copy needs no network.
    if _COMMIT_SHA_RE.match(config.revision) and not config.force:
        existing = _load_complete(config.dataset_dir / config.revision, config)
        if existing is not None:
            return existing

    sha, info = _resolve_revision(config.dataset_id, config.revision)
    target_dir = config.dataset_dir / sha

    if not config.force:
        existing = _load_complete(target_dir, config)
        if existing is not None:
            return existing
    elif target_dir.exists():
        logger.info("Force enabled: replacing existing copy at %s", target_dir)

    staging_dir = config.dataset_dir / f"{sha}.partial"
    try:
        _reset_dir(staging_dir)
        source_dir = staging_dir / SOURCE_DIRNAME
        _download_source_files(config.dataset_id, sha, source_dir)
        splits = _load_splits(config.dataset_id, sha, config.expected_splits)
        split_summaries = _export_splits(splits, staging_dir)
        metadata = _build_metadata(config, sha, info, split_summaries, staging_dir)
        _write_json(staging_dir / METADATA_FILENAME, metadata)
        _promote(staging_dir, target_dir)
        (config.dataset_dir / LATEST_POINTER_FILENAME).write_text(sha + "\n", encoding="utf-8")
    except DatasetAcquisitionError:
        _cleanup(staging_dir)
        raise
    except Exception as exc:
        _cleanup(staging_dir)
        raise DatasetAcquisitionError(
            f"Failed while saving dataset ({type(exc).__name__}: {exc})"
        ) from exc

    total_rows = sum(s["num_rows"] for s in metadata["splits"].values())
    logger.info("Saved %s rows at revision %s to %s", f"{total_rows:,}", sha[:12], target_dir)
    return AcquisitionResult(sha, target_dir, metadata, downloaded=True)


def load_config_file(path: Path) -> dict[str, Any]:
    """Read acquisition settings from a TOML file; return {} if the file is absent."""
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as fh:
            raw = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise DatasetAcquisitionError(f"Cannot read config file {path}: {exc}") from exc
    dataset = raw.get("dataset", {})
    paths = raw.get("paths", {})
    settings: dict[str, Any] = {}
    if "id" in dataset:
        settings["dataset_id"] = dataset["id"]
    if "revision" in dataset:
        settings["revision"] = dataset["revision"]
    if "expected_splits" in dataset:
        settings["expected_splits"] = tuple(dataset["expected_splits"])
    if "raw_dir" in paths:
        settings["raw_dir"] = Path(paths["raw_dir"])
    return settings


# --------------------------------------------------------------------------------------
# Remote steps
# --------------------------------------------------------------------------------------


def _resolve_revision(dataset_id: str, revision: str) -> tuple[str, Any]:
    """Turn a branch, tag or SHA into an immutable commit SHA."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import (
        GatedRepoError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    logger.info("Resolving %s@%s on the Hugging Face Hub", dataset_id, revision)
    try:
        info = HfApi().dataset_info(dataset_id, revision=revision)
    except GatedRepoError as exc:
        raise DatasetAcquisitionError(
            f"{dataset_id} is gated. Accept its terms on the Hub and log in with `hf auth login`."
        ) from exc
    except RepositoryNotFoundError as exc:
        raise DatasetAcquisitionError(f"Dataset not found on the Hub: {dataset_id}") from exc
    except RevisionNotFoundError as exc:
        raise DatasetAcquisitionError(f"Revision {revision!r} not found for {dataset_id}") from exc
    except Exception as exc:  # network failures surface as several library-specific types
        raise DatasetAcquisitionError(
            f"Could not reach the Hugging Face Hub ({type(exc).__name__}: {exc}). "
            "Check your internet connection and try again."
        ) from exc

    if not info.sha:
        raise DatasetAcquisitionError(f"The Hub returned no commit SHA for {dataset_id}@{revision}")
    if info.sha != revision:
        logger.info("Resolved %s -> %s", revision, info.sha)
    return info.sha, info


def _download_source_files(dataset_id: str, sha: str, source_dir: Path) -> None:
    """Copy the repository's original files, unchanged, into ``source_dir``."""
    from huggingface_hub import snapshot_download

    logger.info("Downloading original repository files")
    try:
        snapshot_download(
            dataset_id,
            repo_type="dataset",
            revision=sha,
            local_dir=source_dir,
        )
    except Exception as exc:
        raise DatasetAcquisitionError(
            f"Failed to download source files ({type(exc).__name__}: {exc})"
        ) from exc
    # snapshot_download keeps bookkeeping files here; they are not part of the dataset.
    shutil.rmtree(source_dir / ".cache", ignore_errors=True)


def _load_splits(dataset_id: str, sha: str, expected_splits: Sequence[str]) -> dict[str, Any]:
    """Load every split with `datasets` and check the split names."""
    from datasets import DatasetDict, load_dataset

    logger.info("Loading splits with the datasets library")
    try:
        loaded = load_dataset(dataset_id, revision=sha)
    except Exception as exc:
        raise DatasetAcquisitionError(
            f"Failed to load dataset ({type(exc).__name__}: {exc})"
        ) from exc

    if not isinstance(loaded, DatasetDict):
        raise DatasetAcquisitionError(f"Expected a DatasetDict, got {type(loaded).__name__}")

    available = sorted(loaded.keys())
    missing = sorted(set(expected_splits) - set(available))
    unexpected = sorted(set(available) - set(expected_splits))
    if missing:
        raise DatasetAcquisitionError(
            f"Missing expected split(s) {missing}; the dataset provides {available}"
        )
    if unexpected:
        logger.warning("Dataset has extra split(s) %s; they are saved too", unexpected)
    counts = ", ".join(f"{k} ({loaded[k].num_rows:,})" for k in available)
    logger.info("Splits verified: %s", counts)
    return dict(loaded)


# --------------------------------------------------------------------------------------
# Local steps
# --------------------------------------------------------------------------------------


def _export_splits(splits: dict[str, Any], out_dir: Path) -> dict[str, dict[str, Any]]:
    """Write each split to Parquet unchanged and return a schema summary per split."""
    summaries: dict[str, dict[str, Any]] = {}
    for name, split in splits.items():
        path = out_dir / f"{name}.parquet"
        split.to_parquet(str(path))
        summaries[name] = {
            "num_rows": split.num_rows,
            "num_columns": len(split.column_names),
            "columns": list(split.column_names),
            "features": split.features.to_dict(),
            "file": path.name,
        }
    return summaries


def _build_metadata(
    config: AcquisitionConfig,
    sha: str,
    info: Any,
    split_summaries: dict[str, dict[str, Any]],
    staging_dir: Path,
) -> dict[str, Any]:
    card = info.card_data.to_dict() if getattr(info, "card_data", None) else {}
    last_modified = getattr(info, "last_modified", None)
    return {
        "dataset_id": config.dataset_id,
        "source_url": f"https://huggingface.co/datasets/{config.dataset_id}",
        "requested_revision": config.revision,
        "resolved_revision": sha,
        "license": card.get("license"),
        "hub_last_modified": last_modified.isoformat() if last_modified else None,
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "splits": split_summaries,
        "files": _file_manifest(staging_dir),
        "environment": {
            "python": platform.python_version(),
            "datasets": _pkg_version("datasets"),
            "huggingface_hub": _pkg_version("huggingface_hub"),
            "pyarrow": _pkg_version("pyarrow"),
        },
    }


def _file_manifest(root: Path) -> list[dict[str, Any]]:
    """Size and SHA-256 of every file under ``root`` (metadata.json excluded)."""
    manifest = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if rel == METADATA_FILENAME:
            continue
        manifest.append({"path": rel, "size_bytes": path.stat().st_size, "sha256": _sha256(path)})
    return manifest


def _load_complete(target_dir: Path, config: AcquisitionConfig) -> AcquisitionResult | None:
    """Return the existing download if it is complete and valid, else ``None``."""
    meta_path = target_dir / METADATA_FILENAME
    if not meta_path.is_file():
        return None
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("Unreadable metadata at %s; downloading again", meta_path)
        return None

    if metadata.get("dataset_id") != config.dataset_id:
        logger.warning("Metadata at %s is for another dataset; downloading again", meta_path)
        return None

    for entry in metadata.get("files", []):
        path = target_dir / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["size_bytes"]:
            logger.warning("Missing or changed file %s; downloading again", entry["path"])
            return None
        if config.verify_checksums and _sha256(path) != entry["sha256"]:
            logger.warning("Checksum mismatch for %s; downloading again", entry["path"])
            return None

    missing = set(config.expected_splits) - set(metadata.get("splits", {}))
    if missing:
        logger.warning("Existing copy lacks split(s) %s; downloading again", sorted(missing))
        return None

    check = "checksums verified" if config.verify_checksums else "use --verify to check hashes"
    logger.info("Dataset already present at %s (%s); skipping download", target_dir, check)
    return AcquisitionResult(metadata["resolved_revision"], target_dir, metadata, downloaded=False)


def _promote(staging_dir: Path, target_dir: Path) -> None:
    """Move a finished download into place, replacing any older copy."""
    if target_dir.exists():
        shutil.rmtree(target_dir)
    staging_dir.replace(target_dir)


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def _cleanup(path: Path) -> None:
    if path.exists():
        logger.debug("Removing incomplete download at %s", path)
        shutil.rmtree(path, ignore_errors=True)


def _validate_config(config: AcquisitionConfig) -> None:
    if "/" not in config.dataset_id or config.dataset_id.count("/") != 1:
        raise DatasetAcquisitionError(
            f"Dataset id must look like 'owner/name', got {config.dataset_id!r}"
        )
    if not config.revision:
        raise DatasetAcquisitionError("Revision must not be empty")
    if not config.expected_splits:
        raise DatasetAcquisitionError("At least one expected split is required")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="resolve-ai-download",
        description="Download the raw ResolveAI dataset from the Hugging Face Hub.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"TOML settings file (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument("--dataset-id", help="Hub dataset id, e.g. owner/name")
    parser.add_argument("--revision", help="Branch, tag or commit SHA to download")
    parser.add_argument("--raw-dir", type=Path, help="Output root (default: data/raw)")
    parser.add_argument(
        "--expected-splits", nargs="+", metavar="SPLIT", help="Splits that must exist"
    )
    parser.add_argument("--force", action="store_true", help="Download even if a copy exists")
    parser.add_argument(
        "--verify", action="store_true", help="Recompute SHA-256 hashes of an existing copy"
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        settings = load_config_file(args.config)
        overrides = {
            "dataset_id": args.dataset_id,
            "revision": args.revision,
            "raw_dir": args.raw_dir,
            "expected_splits": tuple(args.expected_splits) if args.expected_splits else None,
        }
        settings.update({k: v for k, v in overrides.items() if v is not None})
        config = AcquisitionConfig(**settings, force=args.force, verify_checksums=args.verify)
        result = acquire_dataset(config)
    except DatasetAcquisitionError as exc:
        logger.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        logger.error("Interrupted; any incomplete download was left in a .partial folder")
        return 130

    if config.revision != result.revision:
        logger.info(
            'For reproducible runs, set revision = "%s" in %s', result.revision, args.config
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
