"""Tests for dataset acquisition. The Hugging Face Hub is faked; no network is used."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import datasets
import huggingface_hub
import pandas as pd
import pytest
from huggingface_hub.errors import RepositoryNotFoundError

from resolve_ai.data import acquisition as acq

DATASET_ID = "owner/tickets"
SHA = "a" * 40


class FakeHub:
    """Stands in for the Hub: one dataset, one commit, one CSV file."""

    def __init__(self, splits=("train",), fail_with: Exception | None = None):
        self.splits = splits
        self.fail_with = fail_with
        self.snapshot_calls = 0
        self.load_calls = 0

    def install(self, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
        hub = self

        class FakeApi:
            def dataset_info(self, repo_id, revision=None):
                if hub.fail_with:
                    raise hub.fail_with
                card = SimpleNamespace(to_dict=lambda: {"license": "cc-by-nc-4.0"})
                return SimpleNamespace(sha=SHA, card_data=card, last_modified=None)

        def fake_snapshot_download(repo_id, *, repo_type, revision, local_dir):
            hub.snapshot_calls += 1
            local_dir = Path(local_dir)
            local_dir.mkdir(parents=True, exist_ok=True)
            (local_dir / "tickets.csv").write_text("subject,body\nVPN,Cannot connect\n")
            (local_dir / ".cache").mkdir()
            (local_dir / ".cache" / "lock").write_text("x")
            return str(local_dir)

        def fake_load_dataset(repo_id, revision=None):
            hub.load_calls += 1
            frame = pd.DataFrame(
                {"subject": ["VPN", "Printer"], "body": ["Cannot connect", "Jammed"]}
            )
            ds = datasets.Dataset.from_pandas(frame, preserve_index=False)
            return datasets.DatasetDict({name: ds for name in hub.splits})

        monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
        monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
        monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
        return self


def make_config(tmp_path: Path, **kwargs) -> acq.AcquisitionConfig:
    return acq.AcquisitionConfig(dataset_id=DATASET_ID, raw_dir=tmp_path / "raw", **kwargs)


def test_download_writes_parquet_source_and_metadata(tmp_path, monkeypatch):
    FakeHub().install(monkeypatch)

    result = acq.acquire_dataset(make_config(tmp_path))

    out = tmp_path / "raw" / "owner__tickets" / SHA
    assert result.downloaded and result.output_dir == out
    assert pd.read_parquet(out / "train.parquet").shape == (2, 2)
    assert (out / "source" / "tickets.csv").is_file()
    assert not (out / "source" / ".cache").exists()
    assert (out.parent / "latest_revision.txt").read_text().strip() == SHA
    assert not (out.parent / f"{SHA}.partial").exists()

    meta = json.loads((out / "metadata.json").read_text())
    assert meta["resolved_revision"] == SHA
    assert meta["requested_revision"] == "main"
    assert meta["license"] == "cc-by-nc-4.0"
    assert meta["splits"]["train"]["num_rows"] == 2
    assert meta["splits"]["train"]["columns"] == ["subject", "body"]
    assert {f["path"] for f in meta["files"]} == {"source/tickets.csv", "train.parquet"}


def test_second_run_skips_download(tmp_path, monkeypatch):
    hub = FakeHub().install(monkeypatch)
    acq.acquire_dataset(make_config(tmp_path))

    result = acq.acquire_dataset(make_config(tmp_path))

    assert not result.downloaded
    assert hub.snapshot_calls == 1 and hub.load_calls == 1


def test_pinned_sha_skips_without_contacting_hub(tmp_path, monkeypatch):
    hub = FakeHub().install(monkeypatch)
    acq.acquire_dataset(make_config(tmp_path))
    hub.fail_with = ConnectionError("offline")

    result = acq.acquire_dataset(make_config(tmp_path, revision=SHA, verify_checksums=True))

    assert not result.downloaded


def test_force_downloads_again(tmp_path, monkeypatch):
    hub = FakeHub().install(monkeypatch)
    acq.acquire_dataset(make_config(tmp_path))

    result = acq.acquire_dataset(make_config(tmp_path, force=True))

    assert result.downloaded and hub.snapshot_calls == 2


def test_damaged_copy_is_downloaded_again(tmp_path, monkeypatch):
    hub = FakeHub().install(monkeypatch)
    first = acq.acquire_dataset(make_config(tmp_path))
    (first.output_dir / "train.parquet").unlink()

    result = acq.acquire_dataset(make_config(tmp_path))

    assert result.downloaded and hub.snapshot_calls == 2


def test_missing_expected_split_fails_and_cleans_up(tmp_path, monkeypatch):
    FakeHub(splits=("train",)).install(monkeypatch)

    with pytest.raises(acq.DatasetAcquisitionError, match="Missing expected split"):
        acq.acquire_dataset(make_config(tmp_path, expected_splits=("train", "test")))

    assert not any((tmp_path / "raw" / "owner__tickets").glob("*.partial"))


def test_network_error_is_reported_clearly(tmp_path, monkeypatch):
    FakeHub(fail_with=ConnectionError("no route to host")).install(monkeypatch)

    with pytest.raises(acq.DatasetAcquisitionError, match="Could not reach"):
        acq.acquire_dataset(make_config(tmp_path))


def test_unknown_dataset_is_reported_clearly(tmp_path, monkeypatch):
    response = SimpleNamespace(headers={}, status_code=404, request=None)
    error = RepositoryNotFoundError("404", response=response)
    FakeHub(fail_with=error).install(monkeypatch)

    with pytest.raises(acq.DatasetAcquisitionError, match="not found"):
        acq.acquire_dataset(make_config(tmp_path))


def test_invalid_dataset_id_is_rejected(tmp_path):
    with pytest.raises(acq.DatasetAcquisitionError, match="owner/name"):
        acq.acquire_dataset(acq.AcquisitionConfig(dataset_id="no-slash", raw_dir=tmp_path))


def test_cli_reads_config_and_returns_exit_codes(tmp_path, monkeypatch):
    FakeHub().install(monkeypatch)
    config_file = tmp_path / "data.toml"
    config_file.write_text(
        f'[dataset]\nid = "{DATASET_ID}"\nrevision = "main"\nexpected_splits = ["train"]\n'
        f'[paths]\nraw_dir = "{(tmp_path / "raw").as_posix()}"\n'
    )

    assert acq.main(["--config", str(config_file)]) == 0
    assert (tmp_path / "raw" / "owner__tickets" / SHA / "metadata.json").is_file()
    assert acq.main(["--config", str(config_file), "--dataset-id", "bad"]) == 1
