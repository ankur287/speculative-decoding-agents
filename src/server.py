"""Start/stop llama-server, health check, flag detection and version capture.

Speculation flag names changed across llama.cpp releases (``--draft-max`` in
older builds, ``--spec-draft-n-max`` in newer ones). This module never assumes
one spelling. It reads ``llama-server --help`` from the installed binary and
uses whichever known spelling is listed there. If none is listed, the
configuration is reported as unsupported rather than guessed.
"""
from __future__ import annotations

import os
import re
import signal
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import requests

from src.configs import LlamaCppSettings, SpecConfig

# logical name -> spellings seen across llama.cpp versions, newest first
FLAG_CANDIDATES: dict[str, list[str]] = {
    "model": ["-m", "--model"],
    "model_draft": ["-md", "--model-draft"],
    "draft_max": ["--spec-draft-n-max", "--draft-max", "--draft-n", "--draft"],
    "draft_min": ["--spec-draft-n-min", "--draft-min", "--draft-n-min"],
    "spec_type": ["--spec-type"],
    "n_gpu_layers": ["-ngl", "--n-gpu-layers", "--gpu-layers"],
    "n_gpu_layers_draft": ["-ngld", "--n-gpu-layers-draft", "--gpu-layers-draft"],
    "ctx_size": ["-c", "--ctx-size"],
    "parallel": ["-np", "--parallel"],
    "host": ["--host"],
    "port": ["--port"],
    "jinja": ["--jinja"],
}

LLAMACPP_KINDS = ("base", "draft", "ngram", "draft+ngram")

# log lines that suggest the draft/target pair is not working as intended
PROBLEM_PATTERNS = [
    re.compile(r"vocab.*(not compatible|incompatible|mismatch|differ)", re.I),
    re.compile(r"draft.*(not compatible|incompatible|mismatch)", re.I),
    re.compile(r"failed to load", re.I),
    re.compile(r"speculative decoding.*(disabled|not supported)", re.I),
]


class UnsupportedConfig(RuntimeError):
    """The installed backend cannot run this configuration."""


class FlagNotFound(UnsupportedConfig):
    """None of the known spellings of a flag is listed in --help."""


class ServerStartError(RuntimeError):
    pass


_FLAG_RE = re.compile(r"(?<![\w-])(--?[A-Za-z][A-Za-z0-9-]*)")
_VERSION_RE = re.compile(r"version:\s*(\d+)\s*\(([0-9a-fA-F]+)\)")


@dataclass(frozen=True)
class FlagSet:
    help_text: str
    flags: frozenset

    @classmethod
    def from_help(cls, text: str) -> "FlagSet":
        return cls(help_text=text, flags=frozenset(_FLAG_RE.findall(text)))

    def has(self, flag: str) -> bool:
        return flag in self.flags

    def resolve(self, logical: str, required: bool = True) -> str | None:
        candidates = FLAG_CANDIDATES[logical]
        for c in candidates:
            if c in self.flags:
                return c
        if required:
            raise FlagNotFound(
                f"none of {candidates} is listed in llama-server --help (needed for {logical!r}); "
                "check the installed version"
            )
        return None

    def supports_value(self, value: str) -> bool:
        """True if ``value`` (e.g. an n-gram mode name) appears as a word in --help."""
        return re.search(rf"(?<![\w-]){re.escape(value)}(?![\w-])", self.help_text) is not None

    def resolved_map(self) -> dict[str, str | None]:
        return {k: self.resolve(k, required=False) for k in FLAG_CANDIDATES}


# ------------------------------------------------------------- binary probing
def _run_binary(binary: Sequence[str], arg: str, timeout: float) -> str:
    try:
        p = subprocess.run([*binary, arg], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        raise ServerStartError(f"could not run {' '.join(binary)} {arg}: {e}") from e
    return (p.stdout or "") + (p.stderr or "")


def get_help(binary: Sequence[str], timeout: float = 60.0) -> str:
    text = _run_binary(binary, "--help", timeout)
    if not _FLAG_RE.search(text):
        raise ServerStartError(f"no flags found in `{' '.join(binary)} --help` output")
    return text


def parse_version_text(text: str) -> dict:
    m = _VERSION_RE.search(text)
    return {
        "raw": text.strip(),
        "build": int(m.group(1)) if m else None,
        "commit": m.group(2) if m else None,
    }


def get_version(binary: Sequence[str], timeout: float = 60.0) -> dict:
    return parse_version_text(_run_binary(binary, "--version", timeout))


# --------------------------------------------------------------- command line
def build_llamacpp_command(
    binary: Sequence[str],
    flags: FlagSet,
    spec: SpecConfig,
    settings: LlamaCppSettings,
    *,
    target_path: str,
    draft_path: str | None = None,
    port: int | None = None,
    pair_extra_args: Sequence[str] = (),
) -> list[str]:
    if spec.kind not in LLAMACPP_KINDS:
        raise ValueError(f"{spec.name} ({spec.kind}) is not a llama.cpp configuration")
    port = settings.port if port is None else port
    cmd = list(binary)
    cmd += [flags.resolve("model"), target_path]
    cmd += [flags.resolve("n_gpu_layers"), str(settings.n_gpu_layers)]
    cmd += [flags.resolve("host"), settings.host, flags.resolve("port"), str(port)]
    cmd += [flags.resolve("ctx_size"), str(settings.ctx_size)]
    if p := flags.resolve("parallel", required=False):
        cmd += [p, "1"]  # one slot: requests are sequential, keep KV memory predictable
    if j := flags.resolve("jinja", required=False):
        cmd.append(j)  # tool schemas must be rendered by the model's own template

    if spec.kind in ("draft", "draft+ngram"):
        if not draft_path:
            raise UnsupportedConfig(f"{spec.name} needs a draft model")
        cmd += [flags.resolve("model_draft"), draft_path]
        cmd += [flags.resolve("draft_max"), str(spec.k)]
        if ngld := flags.resolve("n_gpu_layers_draft", required=False):
            cmd += [ngld, str(settings.n_gpu_layers)]
        if spec.draft_min is not None:
            cmd += [flags.resolve("draft_min"), str(spec.draft_min)]

    # Newer builds select the speculation method with --spec-type, and list a
    # "draft-simple" type for classic draft-model speculation. When that type is
    # listed, name it explicitly instead of relying on -md implying it.
    explicit_draft = flags.has("--spec-type") and flags.supports_value("draft-simple")
    if spec.kind == "draft" and explicit_draft:
        cmd += ["--spec-type", "draft-simple"]

    if spec.kind in ("ngram", "draft+ngram"):
        st_flag = flags.resolve("spec_type")
        if not spec.spec_type or not flags.supports_value(spec.spec_type):
            raise UnsupportedConfig(
                f"speculation type {spec.spec_type!r} is not listed in llama-server --help"
            )
        types = spec.spec_type
        if spec.kind == "draft+ngram" and explicit_draft:
            types = f"draft-simple,{spec.spec_type}"
        cmd += [st_flag, types]
        if spec.kind == "ngram" and spec.k:
            cmd += [flags.resolve("draft_max"), str(spec.k)]

    cmd += list(settings.extra_args) + list(pair_extra_args) + list(spec.extra_args)
    return cmd


# ------------------------------------------------------------------- sockets
def port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def wait_port_free(host: str, port: int, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not port_in_use(host, port):
            return True
        time.sleep(0.1)
    return False


def scan_log_text(text: str) -> list[str]:
    hits = []
    for line in text.splitlines():
        if any(p.search(line) for p in PROBLEM_PATTERNS):
            hits.append(line.strip())
    return hits


# -------------------------------------------------------------------- server
class LlamaServer:
    """One llama-server process. Only one should run at a time (see README)."""

    def __init__(
        self,
        cmd: Sequence[str],
        host: str,
        port: int,
        log_path: str | Path,
        health_timeout_s: float = 900.0,
        poll_interval_s: float = 0.25,
        env: dict | None = None,
    ):
        self.cmd = list(cmd)
        self.host = host
        self.port = int(port)
        self.log_path = Path(log_path)
        self.health_timeout_s = health_timeout_s
        self.poll_interval_s = poll_interval_s
        self.env = env
        self.proc: subprocess.Popen | None = None
        self._log_fh = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        if self.proc is not None:
            raise RuntimeError("server already started")
        if port_in_use(self.host, self.port):
            raise ServerStartError(
                f"port {self.port} on {self.host} is already in use; stop the other server first"
            )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = open(self.log_path, "ab")
        self._log_fh.write(f"\n# {time.strftime('%Y-%m-%dT%H:%M:%S')} starting: {' '.join(self.cmd)}\n".encode())
        self._log_fh.flush()
        try:
            self.proc = subprocess.Popen(
                self.cmd,
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env=self.env,
            )
        except OSError as e:
            self._close_log()
            raise ServerStartError(f"could not start {self.cmd[0]}: {e}") from e
        self.wait_healthy()

    def wait_healthy(self) -> None:
        assert self.proc is not None
        deadline = time.monotonic() + self.health_timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                code = self.proc.returncode
                self.proc = None
                self._close_log()
                raise ServerStartError(
                    f"llama-server exited with code {code} during startup. Log tail:\n{self.log_tail()}"
                )
            try:
                r = requests.get(self.base_url + "/health", timeout=2.0)
                if r.status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(self.poll_interval_s)
        self.stop()
        raise ServerStartError(
            f"health check timed out after {self.health_timeout_s}s. Log tail:\n{self.log_tail()}"
        )

    def _signal(self, sig: int) -> None:
        assert self.proc is not None
        try:
            os.killpg(os.getpgid(self.proc.pid), sig)
        except (ProcessLookupError, PermissionError):
            try:
                self.proc.send_signal(sig)
            except ProcessLookupError:
                pass

    def stop(self, timeout_s: float = 30.0) -> None:
        proc = self.proc
        if proc is not None:
            if proc.poll() is None:
                self._signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    self._signal(signal.SIGKILL)
                    proc.wait(timeout=10)
            self.proc = None
            wait_port_free(self.host, self.port, 15.0)
        self._close_log()

    def _close_log(self) -> None:
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            finally:
                self._log_fh = None

    def log_text(self) -> str:
        try:
            return self.log_path.read_bytes().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def log_tail(self, n: int = 40) -> str:
        return "\n".join(self.log_text().splitlines()[-n:])

    def log_problems(self) -> list[str]:
        return scan_log_text(self.log_text())

    def __enter__(self) -> "LlamaServer":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
