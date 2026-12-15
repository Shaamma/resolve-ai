"""Data quality inspection of the raw ticket dataset.

Reads one split of a downloaded revision (see ``acquisition``), measures its structure, quality,
label distributions, duplication, leakage risks and domain relevance, and writes the results as
``report.json`` (every value) and ``report.md`` (readable summary). Every figure is computed from
the data; nothing is estimated by hand.

Run from the repository root::

    uv run resolve-ai-inspect                     # uses configs/data.toml + configs/inspection.toml
    uv run resolve-ai-inspect --output-dir tmp/   # write the report elsewhere
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from resolve_ai.data.acquisition import (
    _COMMIT_SHA_RE,
    DEFAULT_CONFIG_PATH,
    LATEST_POINTER_FILENAME,
    METADATA_FILENAME,
    SOURCE_DIRNAME,
    AcquisitionConfig,
    DatasetAcquisitionError,
    load_config_file,
)

logger = logging.getLogger(__name__)

TEXT_COLUMNS = ("subject", "body", "answer")
LABEL_COLUMNS = ("type", "queue", "priority")
TAG_COLUMNS = tuple(f"tag_{i}" for i in range(1, 9))
LANGUAGE_COLUMN = "language"
VERSION_COLUMN = "version"
MISSING = "<missing>"
DEFAULT_INSPECTION_CONFIG_PATH = Path("configs/inspection.toml")
REPORT_SCHEMA_VERSION = 1
_MAX_SOURCE_FILES = 6  # source attribution tries every file order


class DatasetInspectionError(RuntimeError):
    """Raised when the dataset cannot be found, read or inspected."""


@dataclass(frozen=True)
class InspectionConfig:
    """Settings for one inspection run."""

    output_dir: Path = Path("reports/data_quality")
    split: str = "train"
    focus_language: str = "en"
    top_n: int = 15
    min_tag_support: int = 50
    purity_threshold: float = 0.9
    association_threshold: float = 0.3
    it_core_queues: tuple[str, ...] = ()
    it_core_queue_prefixes: tuple[str, ...] = ()
    it_adjacent_queues: tuple[str, ...] = ()
    it_keywords: tuple[str, ...] = ()


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------


def inspect_dataframe(
    df: pd.DataFrame,
    config: InspectionConfig,
    sources: pd.Series | None = None,
) -> dict[str, Any]:
    """Compute every report section for ``df``. ``sources`` names the file behind each row."""
    if df.empty:
        raise DatasetInspectionError("The dataset is empty; nothing to inspect")
    df = df.reset_index(drop=True)
    if sources is not None:
        sources = sources.reset_index(drop=True)

    focus = df[df[LANGUAGE_COLUMN] == config.focus_language] if LANGUAGE_COLUMN in df else None
    pair_key = _text_key(df, ("subject", "body"), normalise=True)

    report: dict[str, Any] = {
        "overview": overview(df),
        "missing_values": missing_values(df),
        "text_quality": text_quality(df),
        "duplicates": duplicates(df),
        "label_conflicts": label_conflicts(df, pair_key, config.top_n),
        "distributions": {
            "all": label_distributions(df),
            config.focus_language: label_distributions(focus) if focus is not None else None,
        },
        "tags": tag_analysis(df),
        "class_imbalance": {
            "all": {c: class_imbalance(df[c]) for c in _present(df, LABEL_COLUMNS)},
            config.focus_language: (
                {c: class_imbalance(focus[c]) for c in _present(df, LABEL_COLUMNS)}
                if focus is not None
                else None
            ),
        },
        "text_lengths": text_lengths(df),
        "leakage": leakage(df, sources, pair_key, config),
        "domain_relevance": domain_relevance(df, config),
        "sources": source_summary(df, sources) if sources is not None else None,
    }
    report["key_findings"] = key_findings(report, config)
    return report


def run_inspection(revision_dir: Path, config: InspectionConfig) -> dict[str, Any]:
    """Inspect one split of a downloaded revision and return the full report."""
    meta_path = revision_dir / METADATA_FILENAME
    if not meta_path.is_file():
        raise DatasetInspectionError(
            f"No metadata.json in {revision_dir}; run `uv run resolve-ai-download` first"
        )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    split_info = metadata.get("splits", {}).get(config.split)
    if split_info is None:
        raise DatasetInspectionError(
            f"Split {config.split!r} not in metadata; available: {sorted(metadata['splits'])}"
        )

    parquet_path = revision_dir / split_info["file"]
    logger.info("Reading %s", parquet_path)
    try:
        df = pd.read_parquet(parquet_path)
    except (OSError, ValueError) as exc:
        raise DatasetInspectionError(f"Cannot read {parquet_path}: {exc}") from exc
    if len(df) != split_info["num_rows"]:
        raise DatasetInspectionError(
            f"{parquet_path.name} has {len(df)} rows but metadata records {split_info['num_rows']}"
        )

    sources = attribute_sources(df, revision_dir / SOURCE_DIRNAME)
    logger.info("Inspecting %s rows", f"{len(df):,}")
    report = {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": {
            "dataset_id": metadata["dataset_id"],
            "source_url": metadata.get("source_url"),
            "revision": metadata["resolved_revision"],
            "license": metadata.get("license"),
            "split": config.split,
            "file": parquet_path.name,
        },
        "settings": _jsonable(asdict(config)),
    }
    report.update(inspect_dataframe(df, config, sources))
    return report


def write_report(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    """Write ``report.json`` and ``report.md`` into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "report.json"
    md_path = output_dir / "report.md"
    json_path.write_text(
        json.dumps(_jsonable(report), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


def load_inspection_config(path: Path) -> InspectionConfig:
    """Read inspection settings from TOML; missing keys keep their defaults."""
    if not path.is_file():
        logger.warning("No inspection config at %s; using defaults (domain checks off)", path)
        return InspectionConfig()
    try:
        with path.open("rb") as fh:
            raw = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise DatasetInspectionError(f"Cannot read config file {path}: {exc}") from exc

    merged = {**raw.get("report", {}), **raw.get("leakage", {}), **raw.get("domain", {})}
    known = InspectionConfig.__dataclass_fields__
    unknown = sorted(set(merged) - set(known))
    if unknown:
        raise DatasetInspectionError(f"Unknown setting(s) in {path}: {unknown}")
    if "output_dir" in merged:
        merged["output_dir"] = Path(merged["output_dir"])
    for key, value in merged.items():
        if isinstance(value, list):
            merged[key] = tuple(value)
    return InspectionConfig(**merged)


# --------------------------------------------------------------------------------------
# Structure and quality
# --------------------------------------------------------------------------------------


def overview(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "num_records": len(df),
        "num_columns": df.shape[1],
        "shape": list(df.shape),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 2**20, 1),
        "columns": [
            {
                "name": col,
                "dtype": str(df[col].dtype),
                "non_null": int(df[col].notna().sum()),
                "unique": int(df[col].nunique(dropna=True)),
            }
            for col in df.columns
        ],
    }


def missing_values(df: pd.DataFrame) -> list[dict[str, Any]]:
    n = len(df)
    return [
        {"column": col, "missing": int(count), "pct": _pct(count, n)}
        for col, count in df.isna().sum().items()
    ]


def text_quality(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Missing, empty and whitespace-only values per text column."""
    result = {}
    for col in _present(df, TEXT_COLUMNS):
        values = df[col].dropna()
        empty = int((values == "").sum())
        whitespace = int(((values != "") & (values.str.strip() == "")).sum())
        missing = int(df[col].isna().sum())
        unusable = missing + empty + whitespace
        result[col] = {
            "missing": missing,
            "empty": empty,
            "whitespace_only": whitespace,
            "unusable": unusable,
            "unusable_pct": _pct(unusable, len(df)),
        }
    return result


def duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Duplicate counts at increasing levels of looseness."""
    result = {"exact_rows": _duplicate_stats(df.duplicated(keep=False), df.duplicated(), len(df))}
    checks = {
        "subject_body_exact": (("subject", "body"), False),
        "subject_body_normalised": (("subject", "body"), True),
        "body_normalised": (("body",), True),
    }
    for name, (cols, normalise) in checks.items():
        if not set(cols) <= set(df.columns):
            continue
        key = _text_key(df, cols, normalise=normalise)
        valid = df["body"].fillna("").str.strip() != ""
        key = key[valid]
        result[name] = _duplicate_stats(key.duplicated(keep=False), key.duplicated(), len(df))
    result["normalisation"] = "case-folded, whitespace collapsed; missing subject treated as ''"
    return result


def label_conflicts(df: pd.DataFrame, key: pd.Series, top_n: int) -> dict[str, Any]:
    """Duplicate tickets (same normalised subject + body) that carry different labels."""
    labels = _present(df, LABEL_COLUMNS)
    in_group = key.duplicated(keep=False) & (df["body"].fillna("").str.strip() != "")
    groups = df.loc[in_group, labels].assign(_key=key[in_group]).groupby("_key", sort=False)
    sizes = groups.size()

    result: dict[str, Any] = {"duplicate_groups": int(len(sizes)), "by_label": {}}
    any_conflict = pd.Series(False, index=sizes.index)
    distinct = {}
    for col in labels:
        distinct[col] = groups[col].nunique(dropna=True)
        conflict = distinct[col] > 1
        any_conflict |= conflict
        result["by_label"][col] = {
            "conflicting_groups": int(conflict.sum()),
            "rows_in_conflicting_groups": int(sizes[conflict].sum()),
            "pct_of_duplicate_groups": _pct(conflict.sum(), len(sizes)),
        }
    result["any_label"] = {
        "conflicting_groups": int(any_conflict.sum()),
        "rows_in_conflicting_groups": int(sizes[any_conflict].sum()),
        "pct_of_duplicate_groups": _pct(any_conflict.sum(), len(sizes)),
    }

    examples = []
    for group_key in sizes[any_conflict].sort_values(ascending=False).index[:top_n]:
        rows = df.loc[in_group & (key == group_key)]
        examples.append(
            {
                "rows": len(rows),
                "subject": _truncate(rows["subject"].dropna().iloc[0], 70)
                if rows["subject"].notna().any()
                else None,
                **{
                    col: sorted(rows[col].dropna().unique().tolist())
                    for col in labels
                    if distinct[col][group_key] > 1
                },
            }
        )
    result["examples"] = examples
    return result


# --------------------------------------------------------------------------------------
# Distributions
# --------------------------------------------------------------------------------------


def distribution(values: pd.Series) -> dict[str, Any]:
    """Counts and shares of every value, missing included, most frequent first."""
    values = _whole_numbers(values)
    counts = values.astype("object").fillna(MISSING).value_counts()
    return {
        "num_classes": int(values.nunique(dropna=True)),
        "missing": int(values.isna().sum()),
        "values": [
            {"value": str(value), "count": int(count), "pct": _pct(count, len(values))}
            for value, count in counts.items()
        ],
    }


def label_distributions(df: pd.DataFrame) -> dict[str, Any]:
    cols = (LANGUAGE_COLUMN, *LABEL_COLUMNS, VERSION_COLUMN)
    return {"num_records": len(df), **{c: distribution(df[c]) for c in _present(df, cols)}}


def class_imbalance(labels: pd.Series) -> dict[str, Any] | None:
    counts = labels.dropna().value_counts()
    if counts.empty:
        return None
    shares = counts / counts.sum()
    entropy = float(-(shares * np.log(shares)).sum())
    k = len(counts)
    return {
        "labelled_rows": int(counts.sum()),
        "num_classes": k,
        "majority": {"value": str(counts.index[0]), "count": int(counts.iloc[0])},
        "minority": {"value": str(counts.index[-1]), "count": int(counts.iloc[-1])},
        "imbalance_ratio": round(float(counts.iloc[0] / counts.iloc[-1]), 2),
        "normalised_entropy": round(entropy / np.log(k), 3) if k > 1 else 0.0,
        "majority_baseline_accuracy_pct": _pct(counts.iloc[0], counts.sum()),
        "classes_below_1pct": int((shares < 0.01).sum()),
        "classes_below_100_rows": int((counts < 100).sum()),
    }


def tag_analysis(df: pd.DataFrame) -> dict[str, Any] | None:
    cols = _present(df, TAG_COLUMNS)
    if not cols:
        return None
    long = _tags_long(df, cols)
    per_ticket = df[cols].notna().sum(axis=1)
    ticket_counts = long["tag"].value_counts()
    stripped = long["tag"].str.strip()
    variants = (
        long.assign(_fold=stripped.str.casefold())
        .groupby("_fold")["tag"]
        .unique()
        .loc[lambda s: s.map(len) > 1]
    )
    return {
        "tag_columns": list(cols),
        "unique_tags": int(ticket_counts.size),
        "tag_assignments": int(df[cols].notna().sum().sum()),
        "tickets_without_tags": int((per_ticket == 0).sum()),
        "tags_per_ticket": distribution(per_ticket.astype(str))["values"],
        "fill_rate_by_column": {c: _pct(df[c].notna().sum(), len(df)) for c in cols},
        "tags_used_once": int((ticket_counts == 1).sum()),
        "tags_used_under_10_times": int((ticket_counts < 10).sum()),
        "tags_with_surrounding_whitespace": int(long.loc[stripped != long["tag"], "tag"].nunique()),
        "case_variant_groups": int(len(variants)),
        "case_variant_examples": [sorted(v.tolist()) for v in variants.iloc[:10]],
        "top_tags": [
            {"tag": tag, "tickets": int(n), "pct_of_tickets": _pct(n, len(df))}
            for tag, n in ticket_counts.items()
        ],
    }


def text_lengths(df: pd.DataFrame) -> dict[str, Any]:
    """Character and word length statistics per text column, overall and by language."""
    result: dict[str, Any] = {}
    for col in _present(df, TEXT_COLUMNS):
        values = df[col].dropna()
        values = values[values.str.strip() != ""]
        words = values.str.split().str.len()
        entry: dict[str, Any] = {
            "chars": _describe(values.str.len()),
            "words": _describe(words),
            "under_5_words": int((words < 5).sum()),
        }
        if LANGUAGE_COLUMN in df:
            entry["words_by_language"] = {
                str(lang): _describe(words[df.loc[words.index, LANGUAGE_COLUMN] == lang])
                for lang in sorted(df[LANGUAGE_COLUMN].dropna().unique())
            }
        result[col] = entry
    return result


# --------------------------------------------------------------------------------------
# Leakage and domain relevance
# --------------------------------------------------------------------------------------


def leakage(
    df: pd.DataFrame,
    sources: pd.Series | None,
    pair_key: pd.Series,
    config: InspectionConfig,
) -> dict[str, Any]:
    """Signals that would let a model or an evaluation see information it should not."""
    labels = _present(df, LABEL_COLUMNS)
    result: dict[str, Any] = {}

    if "answer" in df:
        result["answer_field"] = {
            "rows_with_answer": int(df["answer"].notna().sum()),
            "pct": _pct(df["answer"].notna().sum(), len(df)),
            "risk": "Answers are written after resolution; they must not be triage inputs.",
        }

    tag_cols = _present(df, TAG_COLUMNS)
    if tag_cols:
        result["tags_vs_labels"] = {
            col: _tag_label_association(df, tag_cols, col, config) for col in labels
        }

    text = _combined_text(df)
    result["label_named_in_text"] = {col: _label_in_text(df[col], text) for col in labels}

    meta: dict[str, pd.Series] = {}
    if LANGUAGE_COLUMN in df:
        meta[LANGUAGE_COLUMN] = df[LANGUAGE_COLUMN]
    if VERSION_COLUMN in df:
        meta[VERSION_COLUMN] = df[VERSION_COLUMN]
    if sources is not None:
        meta["source_file"] = sources
    result["metadata_label_association"] = {
        name: {col: _cramers_v(values, df[col]) for col in labels} for name, values in meta.items()
    }
    result["association_threshold"] = config.association_threshold

    valid = df["body"].fillna("").str.strip() != ""
    dup = pair_key.duplicated(keep=False) & valid
    cross: dict[str, Any] = {"rows_in_duplicate_groups": int(dup.sum())}
    for name, values in (("language", df.get(LANGUAGE_COLUMN)), ("source_file", sources)):
        if values is None:
            continue
        spread = values[dup].groupby(pair_key[dup]).nunique()
        cross[f"groups_spanning_multiple_{name}s"] = int((spread > 1).sum())
    result["split_contamination"] = cross
    return result


def domain_relevance(df: pd.DataFrame, config: InspectionConfig) -> dict[str, Any] | None:
    """How much of the data looks like IT support, by queue and by keyword heuristic."""
    if "queue" not in df or not (config.it_core_queues or config.it_core_queue_prefixes):
        return None
    tier = df["queue"].map(lambda q: _queue_tier(q, config))
    result: dict[str, Any] = {
        "method": "queue tiers from configs/inspection.toml; keyword hits in subject + body",
        "queue_tiers": distribution(tier)["values"],
        "queue_tier_by_language": (
            {
                str(lang): distribution(tier[df[LANGUAGE_COLUMN] == lang])["values"]
                for lang in sorted(df[LANGUAGE_COLUMN].dropna().unique())
            }
            if LANGUAGE_COLUMN in df
            else None
        ),
        "queues_by_tier": {
            name: sorted(df.loc[tier == name, "queue"].dropna().unique().tolist())
            for name in ("it_core", "it_adjacent")
        },
    }
    if config.it_keywords:
        pattern = r"\b(?:" + "|".join(re.escape(k) for k in config.it_keywords) + ")"
        hit = _combined_text(df).str.contains(pattern, case=False, regex=True)
        result["keyword_hit_pct"] = _pct(hit.sum(), len(df))
        result["keyword_hit_pct_by_tier"] = {
            str(name): _pct(hit[tier == name].sum(), (tier == name).sum()) for name in tier.unique()
        }
        by_queue = (
            pd.DataFrame({"queue": df["queue"], "hit": hit})
            .groupby("queue")["hit"]
            .agg(["size", "mean"])
            .sort_values("size", ascending=False)
        )
        result["keyword_hit_pct_by_queue"] = [
            {
                "queue": q,
                "tier": _queue_tier(q, config),
                "rows": int(row["size"]),
                "hit_pct": round(float(row["mean"]) * 100, 2),
            }
            for q, row in by_queue.iterrows()
        ]
    return result


# --------------------------------------------------------------------------------------
# Source files
# --------------------------------------------------------------------------------------


def attribute_sources(df: pd.DataFrame, source_dir: Path) -> pd.Series | None:
    """Name the original CSV each row came from, if the split is those files stacked in order.

    Tries every order of the CSV files and accepts one only if the ``body`` column matches
    row for row. Returns ``None`` when no order matches, so no attribution is ever guessed.
    """
    files = sorted(source_dir.glob("*.csv"))
    if not files or len(files) > _MAX_SOURCE_FILES or "body" not in df:
        return None
    try:
        bodies = {f.name: pd.read_csv(f, usecols=["body"], dtype=str)["body"] for f in files}
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        logger.warning("Cannot read source CSVs for attribution: %s", exc)
        return None
    if sum(len(b) for b in bodies.values()) != len(df):
        logger.warning("Source CSV row counts do not add up to the split; no attribution")
        return None

    target = df["body"].fillna("").to_numpy(dtype=object)
    for order in permutations(bodies):
        stacked = np.concatenate([bodies[name].fillna("").to_numpy(dtype=object) for name in order])
        if np.array_equal(stacked, target):
            logger.info("Rows match source files in order: %s", ", ".join(order))
            return pd.Series(np.repeat(order, [len(bodies[n]) for n in order]), name="source_file")
    logger.warning("No order of the source CSVs reproduces the split; no attribution")
    return None


def source_summary(df: pd.DataFrame, sources: pd.Series) -> list[dict[str, Any]]:
    summary = []
    for name in pd.unique(sources):
        rows = df[sources.to_numpy() == name]
        entry: dict[str, Any] = {
            "file": str(name),
            "rows": len(rows),
            "pct": _pct(len(rows), len(df)),
            "empty_columns": [c for c in df.columns if rows[c].isna().all()],
        }
        for col in (LANGUAGE_COLUMN, VERSION_COLUMN):
            if col in df:
                entry[col] = {
                    str(k): int(v)
                    for k, v in _whole_numbers(rows[col])
                    .astype("object")
                    .fillna(MISSING)
                    .value_counts()
                    .items()
                }
        for col in _present(df, LABEL_COLUMNS):
            entry[f"{col}_classes"] = int(rows[col].nunique(dropna=True))
        summary.append(entry)
    return summary


# --------------------------------------------------------------------------------------
# Findings and Markdown
# --------------------------------------------------------------------------------------


def key_findings(report: dict[str, Any], config: InspectionConfig) -> list[str]:
    """Plain statements generated from the computed numbers (no hand-written figures)."""
    ov = report["overview"]
    n = ov["num_records"]
    found = [f"{n:,} records and {ov['num_columns']} columns."]

    sources = report.get("sources")
    if sources:
        parts = [
            f"{s['file']} ({s['rows']:,} rows, {len(s['empty_columns'])} empty columns)"
            for s in sources
        ]
        found.append(f"The split stacks {len(sources)} source files: " + "; ".join(parts) + ".")

    gaps = [m for m in report["missing_values"] if m["pct"] >= 20]
    if gaps:
        found.append(
            "Columns missing in at least 20% of rows: "
            + ", ".join(f"{m['column']} ({m['pct']}%)" for m in gaps)
            + "."
        )

    dup = report["duplicates"]
    found.append(
        f"Exact duplicate rows: {dup['exact_rows']['redundant_rows']:,}. "
        f"Normalised subject + body duplicates: "
        f"{dup['subject_body_normalised']['redundant_rows']:,} redundant rows in "
        f"{dup['subject_body_normalised']['groups']:,} groups."
    )
    conf = report["label_conflicts"]
    if conf["duplicate_groups"]:
        per_label = ", ".join(
            f"{c} {v['conflicting_groups']:,}" for c, v in conf["by_label"].items()
        )
        found.append(
            f"{conf['any_label']['conflicting_groups']:,} of {conf['duplicate_groups']:,} "
            f"duplicate groups ({conf['any_label']['pct_of_duplicate_groups']}%) disagree on a "
            f"label ({per_label})."
        )

    for col, imb in report["class_imbalance"]["all"].items():
        if imb:
            found.append(
                f"{col}: {imb['num_classes']} classes, majority '{imb['majority']['value']}' "
                f"{imb['majority_baseline_accuracy_pct']}%, imbalance ratio "
                f"{imb['imbalance_ratio']}, {imb['classes_below_1pct']} classes under 1%."
            )

    leak = report["leakage"]
    for meta, by_label in leak["metadata_label_association"].items():
        strong = [
            f"{c} V={v}" for c, v in by_label.items() if v and v >= leak["association_threshold"]
        ]
        if strong:
            found.append(f"'{meta}' is strongly associated with labels: {', '.join(strong)}.")
    for col, assoc in leak.get("tags_vs_labels", {}).items():
        if assoc and assoc["lookup_gain_pp"] >= 10:
            found.append(
                f"tag_1 alone predicts {col} with {assoc['tag_1_lookup_accuracy_pct']}% "
                f"in-sample accuracy vs {assoc['baseline_accuracy_pct']}% baseline."
            )
    split = leak["split_contamination"]
    if "groups_spanning_multiple_source_files" in split:
        found.append(
            f"{split['groups_spanning_multiple_source_files']:,} duplicate groups span more "
            "than one source file; a random split would put copies in both train and test."
        )

    dom = report.get("domain_relevance")
    if dom:
        tiers = ", ".join(f"{t['value']} {t['pct']}%" for t in dom["queue_tiers"])
        found.append(f"Queue tiers: {tiers}.")
    return found


def render_markdown(report: dict[str, Any]) -> str:
    """Readable summary of the report. The JSON holds every value."""
    top_n = report.get("settings", {}).get("top_n", 15)
    lines: list[str] = ["# Data quality report", ""]

    ds = report.get("dataset")
    if ds:
        lines += [
            f"- **Dataset:** [{ds['dataset_id']}]({ds['source_url']}) (license `{ds['license']}`)",
            f"- **Revision:** `{ds['revision']}`, split `{ds['split']}` (`{ds['file']}`)",
            f"- **Generated:** {report['generated_at']} by `resolve-ai-inspect`",
            "",
            "All figures are computed from the data by `resolve_ai.data.inspection`.",
            "",
        ]

    lines += ["## Key findings", ""] + [f"- {f}" for f in report["key_findings"]] + [""]

    ov = report["overview"]
    lines += [
        "## 1. Structure",
        "",
        f"{ov['num_records']:,} records × {ov['num_columns']} columns "
        f"({ov['memory_mb']} MB in memory).",
        "",
    ]
    missing = {m["column"]: m for m in report["missing_values"]}
    lines += _md_table(
        ["Column", "Dtype", "Non-null", "Missing", "Missing %", "Unique"],
        [
            [
                c["name"],
                c["dtype"],
                c["non_null"],
                missing[c["name"]]["missing"],
                missing[c["name"]]["pct"],
                c["unique"],
            ]
            for c in ov["columns"]
        ],
    )

    if report.get("sources"):
        lines += ["## 2. Source files", ""]
        lines += _md_table(
            ["File", "Rows", "Languages", "Version", "Classes (type/queue/priority)", "Empty cols"],
            [
                [
                    s["file"],
                    s["rows"],
                    _inline(s.get("language", {})),
                    _inline(s.get("version", {})),
                    "/".join(str(s.get(f"{c}_classes", "-")) for c in LABEL_COLUMNS),
                    ", ".join(s["empty_columns"]) or "-",
                ]
                for s in report["sources"]
            ],
        )

    lines += ["## 3. Text quality", ""]
    lines += _md_table(
        ["Column", "Missing", "Empty", "Whitespace-only", "Unusable %"],
        [
            [c, v["missing"], v["empty"], v["whitespace_only"], v["unusable_pct"]]
            for c, v in report["text_quality"].items()
        ],
    )

    dup = report["duplicates"]
    lines += ["## 4. Duplicates", "", f"Normalisation: {dup['normalisation']}.", ""]
    lines += _md_table(
        ["Check", "Redundant rows", "Rows in groups", "Groups", "Redundant %"],
        [
            [name, v["redundant_rows"], v["rows_in_groups"], v["groups"], v["redundant_pct"]]
            for name, v in dup.items()
            if isinstance(v, dict)
        ],
    )

    conf = report["label_conflicts"]
    lines += [
        "### Conflicting labels among duplicates",
        "",
        f"{conf['duplicate_groups']:,} groups of normalised subject + body duplicates.",
        "",
    ]
    lines += _md_table(
        ["Label", "Conflicting groups", "Rows in them", "% of groups"],
        [
            [
                c,
                v["conflicting_groups"],
                v["rows_in_conflicting_groups"],
                v["pct_of_duplicate_groups"],
            ]
            for c, v in {**conf["by_label"], "any": conf["any_label"]}.items()
        ],
    )
    if conf["examples"]:
        lines += ["Largest conflicting groups:", ""]
        lines += _md_table(
            ["Rows", "Subject", "Conflicting labels"],
            [
                [
                    e["rows"],
                    e["subject"] or "-",
                    "; ".join(f"{c}: {', '.join(e[c])}" for c in LABEL_COLUMNS if c in e),
                ]
                for e in conf["examples"][:5]
            ],
        )

    lines += ["## 5. Distributions", ""]
    for scope, dists in report["distributions"].items():
        if not dists:
            continue
        lines += [f"### Scope: {scope} ({dists['num_records']:,} records)", ""]
        for col in (LANGUAGE_COLUMN, *LABEL_COLUMNS, VERSION_COLUMN):
            if col not in dists:
                continue
            d = dists[col]
            shown = d["values"][:top_n]
            lines += [f"**{col}** ({d['num_classes']} classes, {d['missing']:,} missing)", ""]
            lines += _md_table(
                ["Value", "Count", "%"], [[v["value"], v["count"], v["pct"]] for v in shown]
            )
            if len(d["values"]) > len(shown):
                lines[-1:] = [f"*{len(d['values']) - len(shown)} more values in report.json.*", ""]

    tags = report.get("tags")
    if tags:
        lines += [
            "## 6. Tags",
            "",
            f"- {tags['unique_tags']:,} unique tags, {tags['tag_assignments']:,} assignments; "
            f"{tags['tickets_without_tags']:,} tickets have no tags.",
            f"- Tags used once: {tags['tags_used_once']:,}; used under 10 times: "
            f"{tags['tags_used_under_10_times']:,}.",
            f"- Case-variant groups: {tags['case_variant_groups']:,}; tags with surrounding "
            f"whitespace: {tags['tags_with_surrounding_whitespace']:,}.",
            f"- Fill rate by column (%): {_inline(tags['fill_rate_by_column'])}.",
        ]
        if tags["case_variant_examples"]:
            examples = "; ".join(" / ".join(group) for group in tags["case_variant_examples"][:5])
            lines += [f"- Case-variant examples: {examples}."]
        lines += [""]
        lines += _md_table(
            ["Tag", "Tickets", "% of tickets"],
            [[t["tag"], t["tickets"], t["pct_of_tickets"]] for t in tags["top_tags"][:top_n]],
        )

    lines += ["## 7. Class imbalance", ""]
    for scope, by_label in report["class_imbalance"].items():
        if not by_label:
            continue
        lines += [f"Scope: **{scope}**", ""]
        lines += _md_table(
            ["Label", "Classes", "Majority", "Minority", "Ratio", "Norm. entropy", "<1% classes"],
            [
                [
                    c,
                    v["num_classes"],
                    f"{v['majority']['value']} ({v['majority']['count']:,})",
                    f"{v['minority']['value']} ({v['minority']['count']:,})",
                    v["imbalance_ratio"],
                    v["normalised_entropy"],
                    v["classes_below_1pct"],
                ]
                for c, v in by_label.items()
                if v
            ],
        )

    lines += ["## 8. Text lengths", ""]
    lines += _md_table(
        ["Column", "Unit", "Count", "Mean", "p5", "Median", "p95", "p99", "Max"],
        [
            [col, unit, s["count"], s["mean"], s["p5"], s["p50"], s["p95"], s["p99"], s["max"]]
            for col, entry in report["text_lengths"].items()
            for unit, s in (("chars", entry["chars"]), ("words", entry["words"]))
        ],
    )
    lines += [
        "Texts under 5 words: "
        + ", ".join(f"{c} {e['under_5_words']:,}" for c, e in report["text_lengths"].items())
        + ".",
        "",
    ]

    leak = report["leakage"]
    lines += ["## 9. Potential data leakage", ""]
    if "answer_field" in leak:
        a = leak["answer_field"]
        lines += [f"- **answer**: {a['rows_with_answer']:,} rows ({a['pct']}%). {a['risk']}"]
    for col, assoc in leak.get("tags_vs_labels", {}).items():
        if assoc:
            lines += [
                f"- **tags → {col}**: tag_1 lookup {assoc['tag_1_lookup_accuracy_pct']}% vs "
                f"baseline {assoc['baseline_accuracy_pct']}% (in-sample); "
                f"{len(assoc['high_purity_tags'])} tags with ≥{assoc['min_support']} tickets "
                f"are ≥{assoc['purity_threshold']:.0%} one {col}"
                + (
                    ": "
                    + ", ".join(
                        f"{t['tag']} → {t['label']} ({t['purity_pct']}%)"
                        for t in assoc["high_purity_tags"][:5]
                    )
                    if assoc["high_purity_tags"]
                    else ""
                )
                + "."
            ]
    for col, v in leak["label_named_in_text"].items():
        lines += [f"- **{col} named in subject/body**: {v['pct']}% of labelled rows."]
    lines += [
        "  (Whole-word match of the label value. Everyday words such as 'change' or 'request' "
        "inflate this, so read it as an upper bound.)"
    ]
    split = leak["split_contamination"]
    lines += [
        "- **Split contamination**: "
        + "; ".join(f"{k.replace('_', ' ')}: {v:,}" for k, v in split.items())
        + ".",
        "",
        f"Cramér's V between metadata and labels (≥{leak['association_threshold']} is strong):",
        "",
    ]
    assoc_table = leak["metadata_label_association"]
    label_cols = [c for c in LABEL_COLUMNS if any(c in v for v in assoc_table.values())]
    lines += _md_table(
        ["Metadata", *label_cols],
        [[m, *(v.get(c) for c in label_cols)] for m, v in assoc_table.items()],
    )

    dom = report.get("domain_relevance")
    if dom:
        lines += ["## 10. Domain relevance (IT support)", "", f"Method: {dom['method']}.", ""]
        lines += _md_table(
            ["Tier", "Rows", "%"], [[t["value"], t["count"], t["pct"]] for t in dom["queue_tiers"]]
        )
        for name, queues in dom["queues_by_tier"].items():
            lines += [f"- {name}: {', '.join(queues) or '-'}"]
        lines += [""]
        if "keyword_hit_pct" in dom:
            lines += [
                f"IT keyword hit rate: {dom['keyword_hit_pct']}% overall; by tier: "
                f"{_inline(dom['keyword_hit_pct_by_tier'])}.",
                "",
            ]
            lines += _md_table(
                ["Queue", "Tier", "Rows", "Keyword hit %"],
                [
                    [q["queue"], q["tier"], q["rows"], q["hit_pct"]]
                    for q in dom["keyword_hit_pct_by_queue"][:top_n]
                ],
            )
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _present(df: pd.DataFrame, cols: Sequence[str]) -> list[str]:
    return [c for c in cols if c in df.columns]


def _pct(part: Any, whole: Any) -> float:
    return round(float(part) / float(whole) * 100, 2) if whole else 0.0


def _whole_numbers(values: pd.Series) -> pd.Series:
    """Show a float column holding only whole numbers (floats because of NaN) as integers."""
    if pd.api.types.is_float_dtype(values):
        present = values.dropna()
        if (present == present.round()).all():
            return values.astype("Int64")
    return values


def _truncate(text: str, width: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: width - 1] + "…"


def _text_key(df: pd.DataFrame, cols: Sequence[str], *, normalise: bool) -> pd.Series:
    parts = []
    for col in cols:
        s = df[col].fillna("").astype(str)
        if normalise:
            s = s.str.casefold().str.split().str.join(" ")
        parts.append(s)
    key = parts[0]
    for part in parts[1:]:
        key = key + "\x1f" + part
    return key


def _combined_text(df: pd.DataFrame) -> pd.Series:
    cols = _present(df, ("subject", "body"))
    return _text_key(df, cols, normalise=False).str.replace("\x1f", " ", regex=False)


def _duplicate_stats(in_group: pd.Series, redundant: pd.Series, total: int) -> dict[str, Any]:
    redundant_rows = int(redundant.sum())
    return {
        "redundant_rows": redundant_rows,
        "rows_in_groups": int(in_group.sum()),
        "groups": int(in_group.sum()) - redundant_rows,
        "redundant_pct": _pct(redundant_rows, total),
    }


def _describe(values: pd.Series) -> dict[str, Any]:
    if values.empty:
        return {"count": 0}
    q = values.quantile([0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "count": int(values.size),
        "mean": round(float(values.mean()), 1),
        "std": round(float(values.std()), 1),
        "min": int(values.min()),
        "p5": round(float(q[0.05]), 1),
        "p25": round(float(q[0.25]), 1),
        "p50": round(float(q[0.5]), 1),
        "p75": round(float(q[0.75]), 1),
        "p95": round(float(q[0.95]), 1),
        "p99": round(float(q[0.99]), 1),
        "max": int(values.max()),
    }


def _tags_long(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """One row per (ticket, tag); a tag repeated within a ticket counts once."""
    frames = [pd.DataFrame({"row": df.index, "tag": df[c]}) for c in cols]
    return pd.concat(frames).dropna(subset=["tag"]).drop_duplicates()


def _tag_label_association(
    df: pd.DataFrame, tag_cols: Sequence[str], label: str, config: InspectionConfig
) -> dict[str, Any] | None:
    long = _tags_long(df, tag_cols)
    long = long.assign(label=df[label].to_numpy()[long["row"].to_numpy()]).dropna(subset=["label"])
    if long.empty:
        return None
    by_tag = long.groupby("tag")["label"]
    support = by_tag.size()
    purity = by_tag.agg(lambda s: s.value_counts(normalize=True).iloc[0])
    top = by_tag.agg(lambda s: s.value_counts().index[0])
    flagged = support[(support >= config.min_tag_support) & (purity >= config.purity_threshold)]

    first = df[["tag_1", label]].dropna() if "tag_1" in df else pd.DataFrame()
    lookup = baseline = None
    if not first.empty:
        lookup = _pct(
            first.groupby("tag_1")[label].agg(lambda s: s.value_counts().iloc[0]).sum(), len(first)
        )
        baseline = _pct(first[label].value_counts().iloc[0], len(first))
    return {
        "tag_1_lookup_accuracy_pct": lookup,
        "baseline_accuracy_pct": baseline,
        "lookup_gain_pp": round(lookup - baseline, 2) if lookup is not None else None,
        "min_support": config.min_tag_support,
        "purity_threshold": config.purity_threshold,
        "high_purity_tags": [
            {
                "tag": tag,
                "tickets": int(support[tag]),
                "label": str(top[tag]),
                "purity_pct": round(float(purity[tag]) * 100, 2),
            }
            for tag in flagged.sort_values(ascending=False).index
        ],
    }


def _label_in_text(labels: pd.Series, text: pd.Series) -> dict[str, Any]:
    """Share of labelled rows whose subject or body contains the label value as a phrase."""
    labelled = labels.notna()
    hits = pd.Series(False, index=labels.index)
    for value in labels.dropna().unique():
        mask = labels == value
        words = re.escape(str(value).replace("_", " "))
        hits[mask] = text[mask].str.contains(rf"\b{words}\b", case=False, regex=True)
    return {"rows": int(hits.sum()), "pct": _pct(hits.sum(), labelled.sum())}


def _cramers_v(x: pd.Series, y: pd.Series) -> float | None:
    """Cramér's V between two categorical series; rows with a missing label are dropped."""
    frame = pd.DataFrame({"x": x.astype("object").fillna(MISSING).to_numpy(), "y": y.to_numpy()})
    frame = frame.dropna(subset=["y"])
    table = pd.crosstab(frame["x"], frame["y"]).to_numpy(dtype=float)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    n = table.sum()
    expected = table.sum(axis=1, keepdims=True) @ table.sum(axis=0, keepdims=True) / n
    chi2 = float(((table - expected) ** 2 / expected).sum())
    return round(float(np.sqrt(chi2 / (n * (min(table.shape) - 1)))), 3)


def _queue_tier(queue: Any, config: InspectionConfig) -> str:
    if not isinstance(queue, str):
        return MISSING
    if queue in config.it_core_queues or queue.startswith(tuple(config.it_core_queue_prefixes)):
        return "it_core"
    if queue in config.it_adjacent_queues:
        return "it_adjacent"
    return "non_it"


def _inline(mapping: dict[str, Any]) -> str:
    return ", ".join(
        f"{k}: {v:,}" if isinstance(v, int) else f"{k}: {v}" for k, v in mapping.items()
    )


def _md_cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _md_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(_md_cell(v) for v in row) + " |" for row in rows]
    return [*out, ""]


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def resolve_revision_dir(config: AcquisitionConfig) -> Path:
    """Directory of the configured revision, or of the latest download for a branch name."""
    if _COMMIT_SHA_RE.match(config.revision):
        return config.dataset_dir / config.revision
    pointer = config.dataset_dir / LATEST_POINTER_FILENAME
    if not pointer.is_file():
        raise DatasetInspectionError(
            f"No download found under {config.dataset_dir}; run `uv run resolve-ai-download`"
        )
    return config.dataset_dir / pointer.read_text(encoding="utf-8").strip()


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="resolve-ai-inspect",
        description="Write a data quality report for the downloaded ResolveAI dataset.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Dataset settings (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--inspection-config",
        type=Path,
        default=DEFAULT_INSPECTION_CONFIG_PATH,
        help=f"Inspection settings (default: {DEFAULT_INSPECTION_CONFIG_PATH})",
    )
    parser.add_argument("--revision", help="Commit SHA to inspect (default: from --config)")
    parser.add_argument("--split", help="Split to inspect (default: from inspection config)")
    parser.add_argument("--output-dir", type=Path, help="Where to write report.json/report.md")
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
        if args.revision:
            settings["revision"] = args.revision
        revision_dir = resolve_revision_dir(AcquisitionConfig(**settings))

        config = load_inspection_config(args.inspection_config)
        overrides = {"split": args.split, "output_dir": args.output_dir}
        config = InspectionConfig(
            **{**asdict(config), **{k: v for k, v in overrides.items() if v is not None}}
        )

        report = run_inspection(revision_dir, config)
        json_path, md_path = write_report(report, config.output_dir)
    except (DatasetInspectionError, DatasetAcquisitionError) as exc:
        logger.error("%s", exc)
        return 1

    logger.info("Wrote %s and %s", json_path, md_path)
    for finding in report["key_findings"]:
        logger.info("- %s", finding)
    return 0


if __name__ == "__main__":
    sys.exit(main())
