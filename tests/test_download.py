"""Tests for the download step: checksum gate, checksum record and the source registry.

None of these touch the network or the real file. The fetch function is passed in,
so a fake one writes known bytes and the expected MD5 is computed from those bytes.
"""

import hashlib

import pytest

from keystroke.data.download import (
    CHECKSUM_FILE,
    CMU_PATH,
    DATA_ROOT,
    SOURCES,
    ChecksumError,
    Source,
    download_verified,
    verify_source,
)

PAYLOAD = b"subject,sessionIndex,rep\ns002,1,1\n"
PAYLOAD_MD5 = hashlib.md5(PAYLOAD).hexdigest()
PAYLOAD_SHA256 = hashlib.sha256(PAYLOAD).hexdigest()


def fake_fetch(content):
    """Return a fetch function that writes `content` and counts its calls."""
    calls = []

    def fetch(url, destination):
        calls.append(url)
        destination.write_bytes(content)

    fetch.calls = calls
    return fetch


def test_matching_download_is_kept_and_its_sha256_recorded(tmp_path):
    target = tmp_path / "raw" / "cmu" / "data.csv"
    checksums = tmp_path / "checksums.sha256"
    fetch = fake_fetch(PAYLOAD)

    path = download_verified("http://x/data.csv", target, PAYLOAD_MD5, checksums, tmp_path, fetch)

    assert path == target
    assert target.read_bytes() == PAYLOAD
    # sha256sum format: "<hex>  <path relative to the root>", so `sha256sum -c` can check it.
    assert checksums.read_text() == f"{PAYLOAD_SHA256}  raw/cmu/data.csv\n"


def test_corrupted_download_raises_and_leaves_no_file(tmp_path):
    target = tmp_path / "data.csv"
    checksums = tmp_path / "checksums.sha256"

    with pytest.raises(ChecksumError):
        download_verified(
            "http://x", target, PAYLOAD_MD5, checksums, tmp_path, fake_fetch(b"truncated")
        )

    assert not target.exists()
    assert list(tmp_path.iterdir()) == []  # no temporary file left behind either


def test_existing_good_file_is_not_fetched_again(tmp_path):
    target = tmp_path / "data.csv"
    target.write_bytes(PAYLOAD)
    checksums = tmp_path / "checksums.sha256"
    fetch = fake_fetch(b"should not be used")

    download_verified("http://x", target, PAYLOAD_MD5, checksums, tmp_path, fetch)

    assert fetch.calls == []
    assert target.read_bytes() == PAYLOAD


def test_existing_corrupted_file_raises_instead_of_being_replaced(tmp_path):
    """A bad file on disk is a fact to look at, not something to overwrite silently."""
    target = tmp_path / "data.csv"
    target.write_bytes(b"edited by hand")
    fetch = fake_fetch(PAYLOAD)

    with pytest.raises(ChecksumError):
        download_verified("http://x", target, PAYLOAD_MD5, tmp_path / "c.sha256", tmp_path, fetch)

    assert fetch.calls == []
    assert target.read_bytes() == b"edited by hand"


def test_rerun_keeps_one_checksum_line_per_file_and_preserves_others(tmp_path):
    target = tmp_path / "data.csv"
    checksums = tmp_path / "checksums.sha256"
    checksums.write_text(f"{'0' * 64}  other.zip\n")

    for _ in range(2):
        download_verified("http://x", target, PAYLOAD_MD5, checksums, tmp_path, fake_fetch(PAYLOAD))

    assert checksums.read_text().splitlines() == [
        f"{'0' * 64}  other.zip",
        f"{PAYLOAD_SHA256}  data.csv",
    ]


def test_default_locations_are_absolute():
    assert CMU_PATH.is_absolute() and CHECKSUM_FILE.is_absolute()


def test_sha256_gate_accepts_the_pinned_digest_and_rejects_others(tmp_path):
    """Sources without a published MD5 (Aalto) are gated on a SHA-256 pinned in the code."""
    target = tmp_path / "data.zip"
    checksums = tmp_path / "checksums.sha256"

    download_verified(
        "http://x", target, PAYLOAD_SHA256, checksums, tmp_path, fake_fetch(PAYLOAD), "sha256"
    )
    assert target.read_bytes() == PAYLOAD

    other = tmp_path / "other.zip"
    with pytest.raises(ChecksumError, match="SHA256"):
        download_verified(
            "http://x", other, PAYLOAD_SHA256, checksums, tmp_path, fake_fetch(b"x"), "sha256"
        )
    assert not other.exists()


def test_registry_lists_the_three_sources_with_well_formed_digests():
    assert set(SOURCES) == {"cmu", "aalto", "ca159"}
    hex_length = {"md5": 32, "sha256": 64}
    for source in SOURCES.values():
        assert len(source.digest) == hex_length[source.algorithm]
        assert int(source.digest, 16) >= 0  # hexadecimal
        assert source.target.is_relative_to(DATA_ROOT / "raw")
        assert source.url.startswith("https://")
        assert source.digest_origin  # every expected digest says where it comes from


def test_cmu_entry_keeps_the_published_md5():
    assert SOURCES["cmu"].algorithm == "md5"
    assert SOURCES["cmu"].digest == "470235f96568f28f9ea0da62234ec857"
    assert SOURCES["cmu"].target == CMU_PATH


def test_verify_source_rejects_a_changed_archive(tmp_path):
    target = tmp_path / "a.zip"
    target.write_bytes(PAYLOAD)
    good = hashlib.sha256(PAYLOAD).hexdigest()
    source = Source("https://example.org/a.zip", target, "sha256", good, "pinned")
    assert verify_source(source) == target
    target.write_bytes(PAYLOAD + b"x")
    with pytest.raises(ChecksumError):
        verify_source(source)
