"""Tests for the out-of-git benchmark datasets (bench/external_data.py).

No network: files are served from file:// URLs in a temporary folder.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from typing import TYPE_CHECKING

import pytest

from inundation.bench.external_data import (
    MANIFEST_PATH,
    ExternalDataset,
    ExternalFile,
    MissingDataError,
    fetch,
    is_present,
    load_manifest,
    main,
    require,
)

if TYPE_CHECKING:
    from pathlib import Path


def _zip(path: Path, members: dict[str, bytes]) -> ExternalFile:
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    data = path.read_bytes()
    return ExternalFile(path.name, path.as_uri(), len(data), hashlib.sha256(data).hexdigest())


def _dataset(*files: ExternalFile) -> ExternalDataset:
    return ExternalDataset("demo", "a demo", "nowhere", "none", files)


def test_the_tracked_manifest_lists_the_test_8_zips() -> None:
    manifest = load_manifest()
    files = {f.name: f for f in manifest["ea-test8"].files}
    assert set(files) == {"Test8A_dataset_2010.zip", "Test8B_dataset_2010.zip"}
    for f in files.values():
        assert f.url.startswith("https://zenodo.org/api/records/15256842/files/")
        assert len(f.sha256) == 64
    assert MANIFEST_PATH.name == "manifest.json"


def test_a_dataset_is_downloaded_checked_and_unpacked(tmp_path: Path) -> None:
    served = tmp_path / "served"
    served.mkdir()
    entry = _zip(served / "a.zip", {"A dataset/one.csv": b"x,y\n1,2\n"})
    root = tmp_path / "root"
    folder = fetch(_dataset(entry), root, log=lambda _: None)
    assert folder == root / "demo"
    assert (folder / "A dataset" / "one.csv").read_bytes() == b"x,y\n1,2\n"
    assert (folder / "a.zip").is_file()
    assert require("demo", "A dataset", "one.csv", root=root).is_file()
    # A second fetch keeps the checked file and does not download it again.
    (served / "a.zip").unlink()
    logged: list[str] = []
    fetch(_dataset(entry), root, log=logged.append)
    assert any("present" in line for line in logged)


def test_a_file_with_the_wrong_checksum_is_refused_and_not_kept(tmp_path: Path) -> None:
    entry = _zip(tmp_path / "a.zip", {"one.csv": b"1"})
    wrong = ExternalFile(entry.name, entry.url, entry.size, "0" * 64)
    root = tmp_path / "root"
    with pytest.raises(ValueError, match="sha256"):
        fetch(_dataset(wrong), root, log=lambda _: None)
    assert list((root / "demo").iterdir()) == []


def test_a_member_outside_the_folder_is_refused(tmp_path: Path) -> None:
    entry = _zip(tmp_path / "evil.zip", {"../outside.txt": b"no"})
    with pytest.raises(ValueError, match="outside"):
        fetch(_dataset(entry), tmp_path / "root", log=lambda _: None)
    assert not (tmp_path / "outside.txt").exists()


def test_a_missing_dataset_names_the_recipe(tmp_path: Path) -> None:
    with pytest.raises(MissingDataError, match=r"just benchmark-data ea-test8") as info:
        require("ea-test8", "Test8A dataset 2010", root=tmp_path)
    assert "\n" not in str(info.value)


def test_only_https_and_file_urls_are_fetched(tmp_path: Path) -> None:
    entry = ExternalFile("a.zip", "http://example.invalid/a.zip", 1, "0" * 64)
    with pytest.raises(ValueError, match="only https"):
        fetch(_dataset(entry), tmp_path, log=lambda _: None)


def test_the_command_fetches_named_entries_and_refuses_unknown_ones(tmp_path: Path) -> None:
    entry = _zip(tmp_path / "a.zip", {"one.csv": b"1"})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "demo": {
                    "description": "a demo",
                    "source": "nowhere",
                    "licence": "none",
                    "files": [
                        {
                            "name": entry.name,
                            "url": entry.url,
                            "size": entry.size,
                            "sha256": entry.sha256,
                        }
                    ],
                }
            }
        )
    )
    root = tmp_path / "root"
    assert main(["demo", "--manifest", str(manifest), "--root", str(root)]) == 0
    assert (root / "demo" / "one.csv").is_file()
    assert main(["other", "--manifest", str(manifest), "--root", str(root)]) == 2


def test_all_fetches_every_entry_and_one_failure_does_not_stop_the_others(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = _zip(tmp_path / "a.zip", {"one.csv": b"1"})
    good = {"name": "a.zip", "url": entry.url, "size": entry.size, "sha256": entry.sha256}
    gone = {**good, "url": (tmp_path / "gone.zip").as_uri()}
    about = {"description": "a demo", "source": "nowhere", "licence": "none"}
    manifest = tmp_path / "manifest.json"
    root = tmp_path / "root"
    argv = ["--all", "--manifest", str(manifest), "--root", str(root)]

    manifest.write_text(
        json.dumps({"broken": {**about, "files": [gone]}, "demo": {**about, "files": [good]}})
    )
    assert main(argv) == 1
    assert "just benchmark-data broken" in capsys.readouterr().err
    datasets = load_manifest(manifest)
    assert is_present(datasets["demo"], root)
    assert not is_present(datasets["broken"], root)

    manifest.write_text(json.dumps({"demo": {**about, "files": [good]}}))
    assert main(argv) == 0
