"""Benchmark datasets that stay out of git: download, check and unpack.

Some published benchmark inputs carry no licence that lets the repo hold them. Each is an
entry in ``benchmark_assets/_external/manifest.json`` (tracked): a name, where it comes
from, and per file its URL, size and SHA-256. This module downloads the files of an entry
into ``benchmark_assets/_external/<name>/`` (ignored by git), refuses any file whose size or
checksum differs, and unpacks zips there. A harness asks for a file with ``require``, which
raises ``MissingDataError`` with a one-line hint naming the recipe that fetches it.

Adding a dataset is adding an entry to the manifest.

Run::

    just benchmark-data ea-test8
    just benchmark-data --all
    python -m inundation.bench.external_data --list
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import BinaryIO

EXTERNAL_ROOT = Path(__file__).resolve().parents[2] / "benchmark_assets" / "_external"
MANIFEST_PATH = EXTERNAL_ROOT / "manifest.json"
RECIPE = "just benchmark-data"
_CHUNK = 1 << 20
_TIMEOUT_S = 120.0


class MissingDataError(FileNotFoundError):
    """A benchmark input that is not on disk; the message says how to fetch it."""


@dataclass(frozen=True)
class ExternalFile:
    name: str
    url: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ExternalDataset:
    key: str
    description: str
    source: str
    licence: str
    files: tuple[ExternalFile, ...]


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, ExternalDataset]:
    raw = cast("dict[str, dict[str, Any]]", json.loads(path.read_text(encoding="utf-8")))
    datasets: dict[str, ExternalDataset] = {}
    for key, entry in raw.items():
        files = tuple(
            ExternalFile(str(f["name"]), str(f["url"]), int(f["size"]), str(f["sha256"]).lower())
            for f in cast("list[dict[str, Any]]", entry["files"])
        )
        for f in files:
            if Path(f.name).name != f.name:
                raise ValueError(f"{path}: {key}: file name {f.name!r} is not a plain name")
        datasets[key] = ExternalDataset(
            key, str(entry["description"]), str(entry["source"]), str(entry["licence"]), files
        )
    return datasets


def hint(key: str) -> str:
    return f"run `{RECIPE} {key}` to download it"


def is_present(dataset: ExternalDataset, root: Path = EXTERNAL_ROOT) -> bool:
    """Whether every file of ``dataset`` is on disk at its manifest size (no checksum).

    A download that was cut off between two files leaves a folder that is not present.
    """
    paths = [(root / dataset.key / f.name, f.size) for f in dataset.files]
    return all(path.is_file() and path.stat().st_size == size for path, size in paths)


def require(key: str, *relative: str, root: Path = EXTERNAL_ROOT) -> Path:
    """The path of a fetched dataset's file or folder, or ``MissingDataError``."""
    path = root.joinpath(key, *relative)
    if not path.exists():
        raise MissingDataError(f"{path} is missing: {hint(key)}")
    return path


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _matches(path: Path, entry: ExternalFile) -> bool:
    return path.is_file() and path.stat().st_size == entry.size and sha256_of(path) == entry.sha256


def _urlopen(url: str) -> BinaryIO:
    if not url.startswith(("https://", "file://")):
        raise ValueError(f"refusing to fetch {url!r}: only https and file URLs")
    return cast("BinaryIO", urllib.request.urlopen(url, timeout=_TIMEOUT_S))  # noqa: S310


def _download(entry: ExternalFile, target: Path, opener: Callable[[str], BinaryIO]) -> None:
    part = target.with_name(target.name + ".part")
    try:
        with opener(entry.url) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out, _CHUNK)
        if not _matches(part, entry):
            got = sha256_of(part)
            raise ValueError(
                f"{entry.name}: {part.stat().st_size} bytes, sha256 {got}; "
                f"the manifest wants {entry.size} bytes, sha256 {entry.sha256}"
            )
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def _unpack(archive: Path, into: Path) -> list[str]:
    """Extract a zip into ``into``; refuse members that would land outside it."""
    base = into.resolve()
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        for name in names:
            target = (base / name).resolve()
            if target != base and base not in target.parents:
                raise ValueError(f"{archive.name}: member {name!r} lands outside {into}")
        z.extractall(base)
    return names


def fetch(
    dataset: ExternalDataset,
    root: Path = EXTERNAL_ROOT,
    *,
    opener: Callable[[str], BinaryIO] = _urlopen,
    log: Callable[[str], None] = print,
) -> Path:
    """Download, check and unpack every file of ``dataset``; files already right are kept."""
    folder = root / dataset.key
    folder.mkdir(parents=True, exist_ok=True)
    for entry in dataset.files:
        target = folder / entry.name
        if _matches(target, entry):
            log(f"{dataset.key}: {entry.name} present, sha256 matches")
        else:
            log(f"{dataset.key}: downloading {entry.url}")
            _download(entry, target, opener)
            log(f"{dataset.key}: {entry.name} {entry.size} bytes, sha256 matches")
        if zipfile.is_zipfile(target):
            names = _unpack(target, folder)
            log(f"{dataset.key}: unpacked {len(names)} entries from {entry.name}")
    return folder


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("datasets", nargs="*", help="manifest entries to fetch")
    parser.add_argument("--all", action="store_true", help="fetch every entry of the manifest")
    parser.add_argument("--list", action="store_true", help="list the manifest's entries")
    parser.add_argument("--root", type=Path, default=EXTERNAL_ROOT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    manifest = load_manifest(args.manifest)
    if args.list or not (args.datasets or args.all):
        for key, dataset in manifest.items():
            print(f"{key}: {dataset.description} ({dataset.source}; licence: {dataset.licence})")
        return 0
    unknown = [key for key in args.datasets if key not in manifest]
    if unknown:
        print(f"not in {args.manifest}: {', '.join(unknown)}", file=sys.stderr)
        return 2
    failed: list[str] = []
    for key in manifest if args.all else args.datasets:
        # One source that does not answer does not keep the others from being fetched.
        try:
            folder = fetch(manifest[key], args.root)
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            print(f"{key}: not fetched: {exc}", file=sys.stderr)
            failed.append(key)
        else:
            print(f"{key}: ready in {folder}")
    if failed:
        print(f"failed; try again with `{RECIPE} {' '.join(failed)}`", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
