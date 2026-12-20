from pathlib import Path
from types import SimpleNamespace

from easyllama import deepseek, runtime
from easyllama.config import IMAGE, MODE, Config
from easyllama.helpers.builder import DockerfileCompiler
from easyllama.helpers.docker import DockerRuntime
from easyllama.helpers.orchestrator import ProxyConfigCompiler
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.docker]


def test_deepseek_profile():
    compiler = DockerfileCompiler(Path.cwd())
    stages = compiler.stages(MODE.DEEPSEEK, IMAGE.LLAMACPP)
    assert stages[-2:] == ("qwen-builder", "runtime-llamacpp-deepseek")
    plan = ProxyConfigCompiler(MODE.DEEPSEEK).compile(Path("config/config.deepseek.yml.example"))
    chat, embed, rank = plan.containers
    model = plan.config["models"]["deepseek-chat"]
    assert model["aliases"] == ["qwen3-chat"]
    assert model["concurrencyLimit"] == 16
    assert model["useModelName"] == "deepseek-chat"
    assert "qwen3-chat" not in plan.config["models"]
    assert [c.model_id for c in plan.containers] == [
        "deepseek-chat",
        "qwen3-embeddings",
        "qwen3-reranker",
    ]
    assert chat.memlock and chat.image is IMAGE.LLAMACPP
    command = chat.command[-1]
    assert "/opt/basalt/bin/basalt serve" in command
    assert deepseek.PACK in command
    assert "--max-context 1048576 --max-running 1" in command
    assert "--ple-io direct" in command
    assert "--device none" in embed.command[-1]
    assert "--device CUDA0" in rank.command[-1]
    assert "--vram-reserve-mib 2048" in command
    assert "--pooling last" in embed.command[-1]
    assert "--reranking" in rank.command[-1]


def test_deepseek_total_memory_and_swap():
    docker = SimpleNamespace(
        settings=Config.load(mode_override=MODE.DEEPSEEK),
        _host_capacity=lambda: (32, 125, 2),
    )
    plan = ProxyConfigCompiler(MODE.DEEPSEEK).compile(Path("config/config.deepseek.yml.example"))
    limits = [DockerRuntime._resources(docker, c.image, c.model_id) for c in plan.containers]
    limits.append(DockerRuntime._resources(docker, IMAGE.LLAMASWAP))
    assert sum(item["mem_limit"] for item in limits) == 96_000_000_000
    assert all(item["memswap_limit"] == item["mem_limit"] for item in limits)


def test_prefetch_uses_deepseek_converter(monkeypatch):
    settings = Config.load(mode_override=MODE.DEEPSEEK)
    calls = []
    monkeypatch.setattr(runtime, "prepare_pack", lambda *args: calls.append(args))
    runtime._prefetch_models(settings, ["deepseek-chat"])
    assert calls == [(settings.dirs.root, settings.dirs.models)]


def test_reject_truncated_pack_without_replacing(tmp_path):
    pack = tmp_path / deepseek.PACK
    pack.parent.mkdir()
    pack.write_bytes(b"BASALTMF")
    with pytest.raises(SystemExit, match="incomplete"):
        deepseek.prepare_pack(tmp_path, tmp_path)
    assert pack.read_bytes() == b"BASALTMF"


def test_convert_once_then_reuse(tmp_path, monkeypatch):
    calls = []

    def convert(root, directory, work):
        calls.append(directory)
        result = work / "atomic.basalt"
        result.write_bytes(b"verified")
        return result

    monkeypatch.setattr(deepseek, "_convert", convert)
    monkeypatch.setattr(deepseek, "_check_header", lambda p: p.read_bytes() == b"verified")
    for _ in range(2):
        deepseek.prepare_pack(tmp_path, tmp_path)
    assert calls == [(tmp_path / deepseek.PACK).parent]
    assert (tmp_path / deepseek.PACK).read_bytes() == b"verified"


def test_warmup_deduplicates_alias_only_in_deepseek():
    names = ["qwen3-chat", "deepseek-chat", "qwen3-embeddings", "qwen3-reranker"]
    assert (
        runtime._canonical_warmup_ids(Path("config/config.deepseek.yml.example"), names)
        == names[1:]
    )
    assert (
        runtime._canonical_warmup_ids(Path("config/config.qwen.yml.example"), names[:1])
        == names[:1]
    )
