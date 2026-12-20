"""Prepare the pinned AtomicChat IQ1_M + DSpark pack during host warmup."""

import fcntl
import hashlib
import logging
from pathlib import Path
import shutil
import struct
import subprocess
import tarfile
import tempfile
import urllib.request

REPO = "AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF"
REVISION = "e16033bb865f15aa492b7ab4a8d97c23ed5d88a3"
DRAFT = "DeepSeek-V4.1-Flash-1214-DSpark.gguf"
PACK = "atomic-deepseek/atomic.basalt"
SOURCE = "https://codeload.github.com/jesdga95/basalt/tar.gz/refs/tags/v0.10.0"
SOURCE_HASH = "15e2f3114362bf5127e1adbef4c054b7e954b01ea48f361939e24c2eb30b7aba"
SECTIONS = {
    b"experts": "f5f8c1df56fba9c70ec627791242a8cb9b083905060b28765e599fcbee90d5c0",
    b"engram": "7deeffdb8df6c375fcffa8d0a43799063461dacc26b58b76fcdb2343c267407e",
    b"dspark/gguf": "a1aaeb02e354a51a29f69cebb2705c19d2eead06cba0b5d853d08f541f598a4d",
}
LOG = logging.getLogger(__name__)


def _check_header(pack: Path) -> None:
    """Fast identity and truncation checks. Full verification runs during conversion."""
    with pack.open("rb") as stream:
        header = stream.read(64)
        if len(header) == 64:
            magic, version, count, size = struct.unpack_from("<8sIIQ", header)
            if (magic, version, count, size) == (b"BASALTMF", 2, 13, pack.stat().st_size):
                sections = {}
                for _ in range(count):
                    entry = stream.read(128)
                    if len(entry) != 128:
                        break
                    name, offset, length, digest = struct.unpack("<64sQQ32s16x", entry)
                    if offset + length > size:
                        break
                    sections[name.rstrip(b"\0")] = digest.hex()
                if len(sections) == count and SECTIONS.items() <= sections.items():
                    return
    raise SystemExit(f"Unexpected or incomplete DeepSeek pack at {pack}. Move it aside to rebuild.")


def _verify(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise SystemExit(f"SHA-256 mismatch for {path}")


def _convert(root: Path, directory: Path, work: Path) -> Path:
    from huggingface_hub import hf_hub_download

    manifest = (root / "config/deepseek.sha256").read_text().splitlines()
    shards = {name: digest for digest, name in (line.split() for line in manifest)}
    missing = [name for name in [*shards, DRAFT] if not (directory / name).is_file()]
    required = 255_000_000_000
    if missing:
        from huggingface_hub import HfApi

        info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True)
        sizes = {item.rfilename: item.size for item in info.siblings}
        required += sum(sizes[name] for name in missing)
    if shutil.disk_usage(directory).free < required:
        raise SystemExit(f"DeepSeek preparation requires {required:,} free bytes on {directory}")
    if not shutil.which("uv"):
        raise SystemExit("Install uv to run the isolated Basalt converter")
    for name in missing:
        hf_hub_download(REPO, name, revision=REVISION, local_dir=directory)
    for name, digest in shards.items():
        _verify(directory / name, digest)

    archive = work / "source.tar.gz"
    with urllib.request.urlopen(SOURCE, timeout=120) as response, archive.open("wb") as out:
        shutil.copyfileobj(response, out)
    _verify(archive, SOURCE_HASH)
    with tarfile.open(archive) as source:
        source.extractall(work, filter="data")
    converter = work / "basalt-0.10.0/tools/convert/convert.py"
    python = ["uv", "run", "--no-project", "--isolated", "--python", "3.12"]
    for package in ("numpy==2.5.5", "gguf==0.19.0", "jinja2==3.1.6", "regex", "tokenizers"):
        python.extend(["--with", package])
    python.append("python")
    draft = work / "draft-q8.gguf"
    pack = work / "atomic.basalt"
    first = directory / sorted(shards)[0]
    subprocess.run(
        [*python, root / "scripts/deepseek-basalt-draft.py", directory / DRAFT, draft], check=True
    )
    base = [*python, converter, "--gguf", first]
    subprocess.run([*base, "--out", pack, "--no-vision"], check=True)
    subprocess.run([*base, "--verify", pack], check=True)
    subprocess.run(
        [*python, converter, "--dspark", draft, "--into", pack, "--undo-dir", work / "undo"],
        check=True,
    )
    return pack


def prepare_pack(root: Path, models: Path) -> None:
    pack = models / PACK
    pack.parent.mkdir(parents=True, exist_ok=True)
    with (pack.parent / ".convert.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if pack.exists():
            _check_header(pack)
            LOG.info("Using existing DeepSeek pack %s", pack)
            return
        with tempfile.TemporaryDirectory(dir=pack.parent, prefix=".convert-") as tmp:
            result = _convert(root, pack.parent, Path(tmp))
            _check_header(result)
            result.rename(pack)
