"""Tests for dataset inspection, on a small hand-built dataset with known answers."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from resolve_ai.data import inspection as ins

SHA = "b" * 40
TAGS = {f"tag_{i}": None for i in range(1, 9)}


def ticket(**fields) -> dict:
    base = {
        "subject": None,
        "body": None,
        "answer": None,
        "type": None,
        "queue": None,
        "priority": None,
        "language": None,
        "version": np.nan,
        **TAGS,
    }
    return {**base, **fields}


@pytest.fixture
def tickets() -> pd.DataFrame:
    vpn = {
        "answer": "Restart the client",
        "queue": "IT Support",
        "priority": "high",
        "language": "en",
        "version": 400.0,
        "tag_1": "Network",
    }
    invoice = {
        "body": "Invoice is wrong",
        "type": "Request",
        "queue": "Billing and Payments",
        "priority": "low",
        "language": "de",
        "tag_1": "billing",
    }
    rows = [
        # 0 and 1: same ticket after normalisation, but different type -> a label conflict
        ticket(subject="VPN down", body="Cannot connect to VPN", type="Incident", **vpn),
        ticket(subject="vpn  DOWN", body="cannot connect to vpn ", type="Request", **vpn),
        # 2 and 3: exact duplicate rows
        ticket(**invoice),
        ticket(**invoice),
        # 4: whitespace-only body, empty answer, case variant of tag "billing"
        ticket(
            subject="Printer jam",
            body="   ",
            answer="",
            type="Request",
            queue="Product Support",
            priority="medium",
            language="en",
            version=51.0,
            tag_1="Billing",
        ),
        # 5: missing body, no type, non-IT queue
        ticket(subject="Hello", queue="Pets & Animals/Pet Services", priority="low", language="de"),
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def config() -> ins.InspectionConfig:
    return ins.InspectionConfig(
        min_tag_support=1,
        it_core_queues=("IT Support",),
        it_adjacent_queues=("Product Support",),
        it_keywords=("vpn", "printer"),
    )


def test_structure_and_text_quality(tickets, config):
    report = ins.inspect_dataframe(tickets, config)

    assert report["overview"]["num_records"] == 6
    assert report["overview"]["shape"] == [6, 16]
    missing = {m["column"]: m for m in report["missing_values"]}
    assert missing["type"]["missing"] == 1 and missing["type"]["pct"] == 16.67
    body = report["text_quality"]["body"]
    assert (body["missing"], body["empty"], body["whitespace_only"]) == (1, 0, 1)
    answer = report["text_quality"]["answer"]
    assert (answer["missing"], answer["empty"]) == (3, 1)


def test_duplicates_and_label_conflicts(tickets, config):
    report = ins.inspect_dataframe(tickets, config)

    dup = report["duplicates"]
    assert dup["exact_rows"]["redundant_rows"] == 1
    assert dup["subject_body_exact"]["redundant_rows"] == 1
    assert dup["subject_body_normalised"] == {
        "redundant_rows": 2,
        "rows_in_groups": 4,
        "groups": 2,
        "redundant_pct": 33.33,
    }
    conflicts = report["label_conflicts"]
    assert conflicts["by_label"]["type"]["conflicting_groups"] == 1
    assert conflicts["by_label"]["queue"]["conflicting_groups"] == 0
    assert conflicts["examples"][0]["type"] == ["Incident", "Request"]


def test_distributions_imbalance_and_tags(tickets, config):
    report = ins.inspect_dataframe(tickets, config)

    type_dist = report["distributions"]["all"]["type"]
    assert type_dist["missing"] == 1
    assert type_dist["values"][0] == {"value": "Request", "count": 4, "pct": 66.67}
    versions = [v["value"] for v in report["distributions"]["all"]["version"]["values"]]
    assert "400" in versions and "400.0" not in versions
    assert report["distributions"]["en"]["num_records"] == 3

    imbalance = report["class_imbalance"]["all"]["type"]
    assert imbalance["majority"] == {"value": "Request", "count": 4}
    assert imbalance["imbalance_ratio"] == 4.0

    tags = report["tags"]
    assert tags["unique_tags"] == 3
    assert tags["case_variant_groups"] == 1
    assert tags["tickets_without_tags"] == 1


def test_text_lengths(tickets, config):
    lengths = ins.inspect_dataframe(tickets, config)["text_lengths"]

    # Bodies with text: "Cannot connect to VPN" (4 words), "cannot connect to vpn " (4),
    # "Invoice is wrong" (3) twice.
    assert lengths["body"]["words"]["count"] == 4
    assert lengths["body"]["words"]["max"] == 4
    assert lengths["body"]["under_5_words"] == 4


def test_leakage_and_domain_relevance(tickets, config):
    report = ins.inspect_dataframe(tickets, config)

    leak = report["leakage"]
    assert leak["answer_field"]["rows_with_answer"] == 3
    assert leak["split_contamination"]["rows_in_duplicate_groups"] == 4
    assert leak["metadata_label_association"]["language"]["queue"] is not None

    domain = report["domain_relevance"]
    tiers = {t["value"]: t["count"] for t in domain["queue_tiers"]}
    assert tiers == {"it_core": 2, "it_adjacent": 1, "non_it": 3}
    assert domain["keyword_hit_pct"] == 50.0


def test_cramers_v_detects_perfect_association():
    x = pd.Series(["a", "a", "b", "b"])
    assert ins._cramers_v(x, pd.Series(["x", "x", "y", "y"])) == 1.0
    assert ins._cramers_v(x, pd.Series(["x", "y", "x", "y"])) == 0.0


def test_source_attribution_finds_file_order(tmp_path):
    pd.DataFrame({"body": ["a1", "a2"]}).to_csv(tmp_path / "a.csv", index=False)
    pd.DataFrame({"body": ["b1"]}).to_csv(tmp_path / "b.csv", index=False)

    sources = ins.attribute_sources(pd.DataFrame({"body": ["b1", "a1", "a2"]}), tmp_path)
    assert sources.tolist() == ["b.csv", "a.csv", "a.csv"]

    assert ins.attribute_sources(pd.DataFrame({"body": ["a1", "b1", "a2"]}), tmp_path) is None


def test_empty_dataset_and_unknown_setting_are_rejected(tmp_path, config):
    with pytest.raises(ins.DatasetInspectionError, match="empty"):
        ins.inspect_dataframe(pd.DataFrame(columns=["body"]), config)

    bad = tmp_path / "inspection.toml"
    bad.write_text("[report]\nnot_a_setting = 1\n")
    with pytest.raises(ins.DatasetInspectionError, match="not_a_setting"):
        ins.load_inspection_config(bad)


def test_cli_writes_json_and_markdown(tmp_path, tickets):
    revision_dir = tmp_path / "raw" / "owner__tickets" / SHA
    (revision_dir / "source").mkdir(parents=True)
    tickets.to_parquet(revision_dir / "train.parquet")
    metadata = {
        "dataset_id": "owner/tickets",
        "source_url": "https://huggingface.co/datasets/owner/tickets",
        "resolved_revision": SHA,
        "license": "cc-by-nc-4.0",
        "splits": {"train": {"num_rows": len(tickets), "file": "train.parquet"}},
    }
    (revision_dir / "metadata.json").write_text(json.dumps(metadata))
    data_toml = tmp_path / "data.toml"
    data_toml.write_text(
        f'[dataset]\nid = "owner/tickets"\nrevision = "{SHA}"\n'
        f'[paths]\nraw_dir = "{(tmp_path / "raw").as_posix()}"\n'
    )
    inspection_toml = tmp_path / "inspection.toml"
    inspection_toml.write_text('[domain]\nit_core_queues = ["IT Support"]\n')
    out = tmp_path / "report"

    args = ["--config", str(data_toml), "--inspection-config", str(inspection_toml)]
    assert ins.main([*args, "--output-dir", str(out)]) == 0

    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["dataset"]["revision"] == SHA
    assert report["overview"]["num_records"] == 6
    markdown = (out / "report.md").read_text(encoding="utf-8")
    assert markdown.startswith("# Data quality report")
    assert "## 9. Potential data leakage" in markdown

    assert ins.main([*args, "--revision", "c" * 40, "--output-dir", str(out)]) == 1
