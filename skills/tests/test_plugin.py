"""Plugin packaging and real, license-free MCP stdio checks."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/xverif_plugin.py"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("xverif_plugin", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        os, "environ", {k: v for k, v in os.environ.items() if not k.startswith("XVERIF_")}
    )
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return module


def test_marketplaces_and_manifests():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    for manifest, market, config, token in (
        ("plugin.json", ".agents/plugins/marketplace.json", "mcp.json", "PLUGIN_ROOT"),
        (
            ".claude-plugin/plugin.json",
            ".claude-plugin/marketplace.json",
            ".mcp.json",
            "CLAUDE_PLUGIN_ROOT",
        ),
    ):
        meta = read(manifest)
        assert meta["name"] == "xverif" and meta["version"] == version
        (entry,) = read(market)["plugins"]
        assert entry["name"] == meta["name"]
        src = entry["source"]
        assert (src["path"] if isinstance(src, dict) else src) == "./"
        server = read(config)["mcpServers"]["xverif"]
        assert server["type"] == "stdio" and server["command"] == "python3"
        assert server["args"] == ["${%s}/scripts/xverif_plugin.py" % token, "serve"]
    native = read("mcp_config.json")["mcpServers"]["xverif"]
    assert dict(native, type="stdio") == read("mcp.json")["mcpServers"]["xverif"]
    assert {s.parent.name for s in ROOT.glob("skills/*/SKILL.md")} == {
        "x-npi",
        "xverif",
        "xsimdebug",
        "xverif-admin",
        "xwiki",
    }


def test_opencode_uses_absolute_paths(tmp_path):
    result = subprocess.check_output([sys.executable, SCRIPT, "opencode"], cwd=tmp_path)
    config = json.loads(result)
    assert config["skills"] == [str(ROOT / "skills")]
    entry = config["mcp"]["servers"]["xverif"]
    assert entry["type"] == "local"
    assert entry["command"] == [sys.executable, str(SCRIPT), "serve"]
    assert not list(tmp_path.iterdir())


def test_invalid_shared_runtime_never_uses_bundled_code(plugin, tmp_path, monkeypatch):
    monkeypatch.setenv("XVERIF_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="incomplete shared"):
        plugin.runtime()
    with pytest.raises(ValueError, match="shared"):
        plugin.build()
    with pytest.raises(ValueError, match="managed"):
        plugin.init()
    assert not list(tmp_path.iterdir())


def test_init_publishes_only_after_success(plugin, monkeypatch):
    def fake_create(stage, *, with_pip):
        assert with_pip
        stage.mkdir()

    calls = []

    def install(args, check):
        assert check
        calls.append(args)
        if len(calls) == 1:
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(plugin.venv, "create", fake_create)
    monkeypatch.setattr(plugin.subprocess, "run", install)
    with pytest.raises(subprocess.CalledProcessError):
        plugin.init()
    assert not plugin.env_dir().exists()
    plugin.init()
    plugin.init()
    assert len(calls) == 3
    assert calls[1][1:4] == ["-m", "pip", "install"]
    assert calls[1][4:] == plugin.dependencies()
    assert plugin.interpreter() == plugin.venv_python(plugin.env_dir())


def test_managed_python_selection(plugin, monkeypatch):
    assert plugin.interpreter() == Path(sys.executable)
    plugin.env_dir().mkdir(parents=True)
    assert plugin.interpreter() == plugin.venv_python(plugin.env_dir())
    monkeypatch.setenv("XVERIF_PYTHON", "relative")
    with pytest.raises(ValueError, match="XVERIF_PYTHON"):
        plugin.interpreter()


def test_multi_version_doctor_uses_runtime_toolchain_validation(plugin, monkeypatch):
    monkeypatch.setenv("XVERIF_TOOLCHAINS_CONFIG", "{}")
    with pytest.raises(ValueError, match="build_toolchains"):
        plugin.build()
    result = subprocess.run(
        [sys.executable, SCRIPT, "doctor", "--native"],
        env=dict(os.environ),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert json.loads(result.stdout)["error"]["code"] == "TOOLCHAIN_CONFIG_ERROR"


def test_cache_publication_and_invalidation(plugin, tmp_path, monkeypatch):
    # Simulate only make. Never invoke compilers or require an EDA installation.
    source = tmp_path / "plugin"
    source.mkdir()
    (source / "Makefile").write_text("fixture")
    monkeypatch.setattr(plugin, "ROOT", source)
    monkeypatch.setenv("VERDI_HOME", str(tmp_path / "eda"))
    monkeypatch.setenv("XVERIF_PYTHON", sys.executable)
    calls = []

    def make(args, *, cwd, check):
        assert args[:3] == ["make", "xdebug", "xcov"] and check
        assert cwd.is_relative_to(plugin.cache_dir())
        calls.append(cwd)
        if len(calls) == 1:
            raise subprocess.CalledProcessError(2, args)
        for rel in plugin.NATIVE:
            path = cwd / rel
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text("fixture")
            path.chmod(0o700)

    monkeypatch.setattr(plugin.subprocess, "run", make)
    with pytest.raises(subprocess.CalledProcessError):
        plugin.build()
    assert not plugin.native_dir().exists()
    plugin.build()
    plugin.build()
    assert len(calls) == 2
    plugin.check_native(plugin.native_dir())
    (source / "Makefile").write_text("changed")
    assert not plugin.native_dir().exists()
    (source / "Makefile").write_text("fixture")
    monkeypatch.setenv("VERDI_HOME", str(tmp_path / "other"))
    assert not plugin.native_dir().exists()
    assert list(source.iterdir()) == [source / "Makefile"]


@pytest.mark.parametrize("shared", [False, True])
def test_real_stdio_bit_conversion(plugin, tmp_path, monkeypatch, shared):
    if shared:
        monkeypatch.setenv("XVERIF_HOME", str(ROOT))
        # An empty plugin directory must be enough for a shared runtime.
        monkeypatch.setattr(plugin, "ROOT", tmp_path)
    mode, home = plugin.runtime()
    assert home == ROOT and mode == ("shared" if shared else "self-contained")
    launcher = SCRIPT
    if shared:
        launcher = tmp_path / "plugin copy.py"
        launcher.write_bytes(SCRIPT.read_bytes())
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(launcher), "serve"],
        cwd=str(tmp_path),
        env={
            key: os.environ[key] for key in ("XDG_CACHE_HOME", "XVERIF_HOME") if key in os.environ
        },
    )

    async def exchange():
        with anyio.fail_after(30):
            async with (
                stdio_client(params, errlog=errlog) as streams,
                ClientSession(*streams) as client,
            ):
                await client.initialize()
                tools = {tool.name for tool in (await client.list_tools()).tools}
                assert {"xverif_debug_session_open", "xverif_bit_convert"} <= tools
                result = await client.call_tool(
                    "xverif_bit_convert", {"value": "8'hA5", "output_format": "json"}
                )
                assert not result.isError
                assert "165" in result.content[0].text

    with (tmp_path / "stderr").open("w") as errlog:
        anyio.run(exchange)
