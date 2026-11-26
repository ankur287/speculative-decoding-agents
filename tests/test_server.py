import pytest
import requests

from src.configs import LlamaCppSettings, parse_config_name
from src.server import (
    FlagNotFound,
    FlagSet,
    LlamaServer,
    ServerStartError,
    UnsupportedConfig,
    build_llamacpp_command,
    get_help,
    get_version,
    parse_version_text,
    port_in_use,
    scan_log_text,
)
from tests.fake_llama_server import HELP_NEW, HELP_OLD

SETTINGS = LlamaCppSettings(binary=["llama-server"], port=9000, ctx_size=8192, n_gpu_layers=99)


# ------------------------------------------------------------- flag detection
def test_flags_new_help():
    f = FlagSet.from_help(HELP_NEW)
    assert f.resolve("draft_max") == "--spec-draft-n-max"
    assert f.resolve("draft_min") == "--spec-draft-n-min"
    assert f.resolve("model_draft") == "-md"
    assert f.resolve("spec_type") == "--spec-type"
    assert f.resolve("jinja", required=False) == "--jinja"
    assert f.supports_value("ngram-simple") and f.supports_value("ngram-mod")
    assert not f.supports_value("ngram-cache")


def test_flags_old_help():
    f = FlagSet.from_help(HELP_OLD)
    assert f.resolve("draft_max") == "--draft-max"
    assert f.resolve("spec_type", required=False) is None
    assert f.resolve("jinja", required=False) is None
    with pytest.raises(FlagNotFound):
        f.resolve("spec_type")


def test_flag_regex_ignores_hyphenated_words():
    f = FlagSet.from_help("use non-zero values; see --port N and -m FNAME")
    assert "--port" in f.flags and "-m" in f.flags
    assert "-zero" not in f.flags


def test_resolved_map_lists_every_logical_flag():
    m = FlagSet.from_help(HELP_NEW).resolved_map()
    assert m["draft_max"] == "--spec-draft-n-max" and m["host"] == "--host"


# ------------------------------------------------------------- command lines
def _cmd(help_text, config, **kw):
    return build_llamacpp_command(["llama-server"], FlagSet.from_help(help_text), parse_config_name(config),
                                  SETTINGS, target_path="t.gguf", draft_path=kw.get("draft", "d.gguf"),
                                  port=kw.get("port"))


def test_base_command():
    cmd = _cmd(HELP_NEW, "BASE")
    assert cmd[:3] == ["llama-server", "-m", "t.gguf"]
    assert "-md" not in cmd and "--spec-type" not in cmd
    assert cmd[cmd.index("-ngl") + 1] == "99"
    assert cmd[cmd.index("--port") + 1] == "9000"
    assert cmd[cmd.index("-np") + 1] == "1"
    assert "--jinja" in cmd


def test_draft_command_new_and_old_flags():
    new = _cmd(HELP_NEW, "DRAFT-8", port=9100)
    assert new[new.index("-md") + 1] == "d.gguf"
    assert new[new.index("--spec-draft-n-max") + 1] == "8"
    assert new[new.index("-ngld") + 1] == "99"
    assert new[new.index("--port") + 1] == "9100"
    old = _cmd(HELP_OLD, "DRAFT-2")
    assert old[old.index("--draft-max") + 1] == "2"
    assert "--spec-draft-n-max" not in old


def test_ngram_and_combined_commands():
    ng = _cmd(HELP_NEW, "NGRAM-simple")
    assert ng[ng.index("--spec-type") + 1] == "ngram-simple" and "-md" not in ng
    both = _cmd(HELP_NEW, "DRAFT-4+NGRAM-mod")
    assert both[both.index("--spec-type") + 1] == "ngram-mod" and "-md" in both


def test_unsupported_configs():
    with pytest.raises(UnsupportedConfig):
        _cmd(HELP_NEW, "NGRAM-cache")  # mode not listed in --help
    with pytest.raises(FlagNotFound):
        _cmd(HELP_OLD, "NGRAM-simple")  # no --spec-type at all
    with pytest.raises(UnsupportedConfig):
        _cmd(HELP_NEW, "DRAFT-4", draft=None)
    with pytest.raises(ValueError):
        _cmd(HELP_NEW, "MLX-DRAFT-4")


def test_extra_args_order():
    s = LlamaCppSettings(binary=["x"], extra_args=["--a"])
    spec = parse_config_name("D", {"D": {"kind": "draft", "k": 3, "extra_args": ["--c"]}})
    cmd = build_llamacpp_command(["x"], FlagSet.from_help(HELP_NEW), spec, s, target_path="t", draft_path="d",
                                 pair_extra_args=["--b"])
    assert cmd[-3:] == ["--a", "--b", "--c"]


# ----------------------------------------------------------------- versions
def test_parse_version_text():
    v = parse_version_text("ggml_metal_init: ...\nversion: 5123 (a1b2c3d)\nbuilt with clang")
    assert v["build"] == 5123 and v["commit"] == "a1b2c3d"
    assert parse_version_text("garbage")["build"] is None


def test_scan_log_text():
    log = "loading...\nllama_speculative: draft model vocab must match target model\n" \
          "common_speculative_are_compatible: draft vocab vocab is not compatible\nok"
    hits = scan_log_text(log)
    assert len(hits) == 1 and "not compatible" in hits[0]


# ---------------------------------------------------- process (fake binary)
@pytest.mark.integration
def test_get_help_and_version_from_binary(fake_binary):
    assert "--spec-draft-n-max" in get_help(fake_binary)
    v = get_version(fake_binary)
    assert v["build"] == 4242 and v["commit"] == "abc1234"


@pytest.mark.integration
def test_get_help_missing_binary():
    with pytest.raises(ServerStartError):
        get_help(["/definitely/not/a/llama-server"])


@pytest.mark.integration
def test_server_start_health_stop(fake_binary, free_port, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_STARTUP_DELAY", "0.5")
    monkeypatch.setenv("FAKE_LLAMA_LOG_LINE", "draft vocab is not compatible with target")
    cmd = [*fake_binary, "-m", "t.gguf", "--port", str(free_port)]
    srv = LlamaServer(cmd, "127.0.0.1", free_port, tmp_path / "s.log", health_timeout_s=20)
    with srv:
        assert srv.is_running()
        assert requests.get(srv.base_url + "/health", timeout=2).status_code == 200
        assert any("not compatible" in p for p in srv.log_problems())
    assert not srv.is_running()
    assert not port_in_use("127.0.0.1", free_port)
    assert "starting:" in (tmp_path / "s.log").read_text()


@pytest.mark.integration
def test_server_start_failure_reports_log(fake_binary, free_port, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_FAIL_START", "1")
    srv = LlamaServer([*fake_binary, "--port", str(free_port)], "127.0.0.1", free_port, tmp_path / "s.log",
                      health_timeout_s=20)
    with pytest.raises(ServerStartError) as ei:
        srv.start()
    assert "failed to load model" in str(ei.value)
    assert srv.proc is None


@pytest.mark.integration
def test_server_health_timeout(fake_binary, free_port, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_STARTUP_DELAY", "60")
    srv = LlamaServer([*fake_binary, "--port", str(free_port)], "127.0.0.1", free_port, tmp_path / "s.log",
                      health_timeout_s=1.5)
    with pytest.raises(ServerStartError, match="timed out"):
        srv.start()
    assert not srv.is_running()


@pytest.mark.integration
def test_refuses_busy_port(fake_binary, free_port, tmp_path):
    cmd = [*fake_binary, "--port", str(free_port)]
    with LlamaServer(cmd, "127.0.0.1", free_port, tmp_path / "a.log", health_timeout_s=20):
        other = LlamaServer(cmd, "127.0.0.1", free_port, tmp_path / "b.log", health_timeout_s=5)
        with pytest.raises(ServerStartError, match="already in use"):
            other.start()


def test_draft_simple_named_when_listed():
    from src.configs import LlamaCppSettings, parse_config_name
    from src.server import FlagSet, build_llamacpp_command

    help_text = ("-m FNAME\n-md, --model-draft FNAME\n--spec-draft-n-max N\n"
                 "--draft, --draft-n, --draft-max N   the argument has been removed\n"
                 "--spec-type none,draft-simple,ngram-simple,ngram-mod\n-ngl N\n--host H\n--port P\n-c N\n")
    fs = FlagSet.from_help(help_text)
    st = LlamaCppSettings()
    cmd = build_llamacpp_command(["srv"], fs, parse_config_name("DRAFT-4"), st, target_path="t", draft_path="d")
    assert cmd[cmd.index("--spec-type") + 1] == "draft-simple"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "4" and "--draft-max" not in cmd
    cmd = build_llamacpp_command(["srv"], fs, parse_config_name("DRAFT-4+NGRAM-mod"), st, target_path="t",
                                 draft_path="d")
    assert cmd[cmd.index("--spec-type") + 1] == "draft-simple,ngram-mod"
    cmd = build_llamacpp_command(["srv"], fs, parse_config_name("NGRAM-mod"), st, target_path="t")
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
