"""Download the keystroke datasets and gate each file on a known checksum.

Three sources (decision 005): the CMU benchmark CSV, the Aalto 136M zip and the CA-159
zip from Zenodo. Each has an expected digest in ``SOURCES`` and the place it comes from:
CMU and Zenodo publish an MD5; Aalto publishes none, so its SHA-256 was pinned at the
first download and any later download must reproduce it.

A file that does not match is never used: a fresh download is discarded, and a
mismatching file already on disk is reported rather than overwritten, because it means
someone or something changed it. For every accepted file a SHA-256 is recorded in
``data/checksums.sha256`` (``sha256sum`` format), which the repository commits instead
of the data.

Run as ``python -m keystroke.data.download [cmu] [aalto] [ca159]`` (default: cmu).
"""

import argparse
import hashlib
import shutil
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from keystroke.paths import REPO_ROOT

CMU_URL = "https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv"
CMU_MD5 = "470235f96568f28f9ea0da62234ec857"  # published on https://www.cs.cmu.edu/~keystroke/

DATA_ROOT = REPO_ROOT / "data"
CMU_PATH = DATA_ROOT / "raw" / "cmu" / "DSL-StrongPasswordData.csv"
CHECKSUM_FILE = DATA_ROOT / "checksums.sha256"


@dataclass(frozen=True)
class Source:
    """One downloadable file and the digest it must have."""

    url: str
    target: Path
    algorithm: str  # "md5" or "sha256"
    digest: str
    digest_origin: str


SOURCES = {
    "cmu": Source(
        url=CMU_URL,
        target=CMU_PATH,
        algorithm="md5",
        digest=CMU_MD5,
        digest_origin="published on https://www.cs.cmu.edu/~keystroke/",
    ),
    "aalto": Source(
        url="https://userinterfaces.aalto.fi/136Mkeystrokes/data/Keystrokes.zip",
        target=DATA_ROOT / "raw" / "aalto" / "Keystrokes.zip",
        algorithm="sha256",
        digest="5fb217e0e1273017a6789c5c7ebcc00eed624f2f6426c284da2077a88e270420",
        digest_origin=(
            "no published checksum; pinned at the first download on 2026-12-03 "
            "(1,572,785,433 bytes, equal to the server's Content-Length)"
        ),
    ),
    "ca159": Source(
        url="https://zenodo.org/records/20635546/files/dataset.zip?download=1",
        target=DATA_ROOT / "raw" / "ca159" / "dataset.zip",
        algorithm="md5",
        digest="b75d68b0ffd8035ec8ca4218a14e0111",
        digest_origin="published in Zenodo record 20635546 (API field files[].checksum)",
    ),
}

Fetch = Callable[[str, Path], None]


class ChecksumError(RuntimeError):
    """A file's digest differs from the one it must have."""


def file_digest(path: Path, algorithm: str) -> str:
    """Return the hex digest of a file, read in chunks so large files fit in memory."""
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_url(url: str, destination: Path) -> None:
    """Stream ``url`` into ``destination`` with the standard library only."""
    with urllib.request.urlopen(url) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out)


def record_sha256(checksum_file: Path, path: Path, root: Path) -> None:
    """Write ``path``'s SHA-256 into ``checksum_file``, replacing any older line for it.

    Paths are stored relative to ``root`` so ``sha256sum -c`` works from that directory.
    """
    name = path.relative_to(root).as_posix()
    kept = []
    if checksum_file.exists():
        kept = [
            line
            for line in checksum_file.read_text().splitlines()
            if line and line.split("  ", 1)[1] != name
        ]
    kept.append(f"{file_digest(path, 'sha256')}  {name}")
    checksum_file.write_text("\n".join(kept) + "\n")


def download_verified(
    url: str,
    target: Path,
    expected: str,
    checksum_file: Path,
    root: Path,
    fetch: Fetch = fetch_url,
    algorithm: str = "md5",
) -> Path:
    """Make sure ``target`` holds the file whose ``algorithm`` digest is ``expected``.

    Returns ``target``.

    If ``target`` exists it is checked and never re-fetched. Otherwise the file is fetched
    to a temporary name next to ``target`` and only moved into place once it matches, so
    an interrupted or corrupted download never sits at the real path.

    Raises:
        ChecksumError: the existing file or the fresh download has the wrong digest.

    """
    if target.exists():
        actual = file_digest(target, algorithm)
        if actual != expected:
            raise ChecksumError(
                f"{target} exists but its {algorithm.upper()} is {actual}, expected {expected}. "
                "Inspect it, delete it and run the download again."
            )
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        try:
            fetch(url, partial)
            actual = file_digest(partial, algorithm)
            if actual != expected:
                raise ChecksumError(
                    f"Download from {url} has {algorithm.upper()} {actual}, expected {expected}."
                )
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    record_sha256(checksum_file, target, root)
    return target


def verify_source(source: Source) -> Path:
    """Check that a downloaded file still has its registered digest before it is used.

    Returns its path.

    Raises:
        ChecksumError: the file changed since it was downloaded.

    """
    actual = file_digest(source.target, source.algorithm)
    if actual != source.digest:
        raise ChecksumError(
            f"{source.target} has {source.algorithm.upper()} {actual}, expected {source.digest}."
        )
    return source.target


def main(argv: list[str] | None = None) -> None:
    """Download the named sources into ``data/raw/`` and record their SHA-256."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sources", nargs="*", choices=sorted(SOURCES), default=["cmu"])
    for name in parser.parse_args(argv).sources:
        source = SOURCES[name]
        path = download_verified(
            source.url,
            source.target,
            source.digest,
            CHECKSUM_FILE,
            DATA_ROOT,
            algorithm=source.algorithm,
        )
        print(f"OK {name}: {path} ({source.algorithm.upper()} {source.digest})")


if __name__ == "__main__":
    main()
