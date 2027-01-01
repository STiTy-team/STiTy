"""What a component needs before it can load, checked without the network or a model.

A component's `needs(settings)` returns only what is missing. STOP means it cannot work,
WARN that a feature the config asks for would be off, NOTE that the first start is slower.
"""

import importlib.util
import os
import shutil
import subprocess
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cache
from pathlib import Path

from core.utils import env
from core.utils.paths import get_project_root


class Level(StrEnum):
    STOP = "STOP"
    WARN = "WARN"
    NOTE = "NOTE"


@dataclass(frozen=True)
class Missing:
    level: Level
    what: str
    fix: str


def only_warn(missing: list[Missing], lost: str) -> list[Missing]:
    return [
        replace(m, level=Level.WARN, what=f"{m.what} {lost}") if m.level is Level.STOP else m
        for m in missing
    ]


def env_key(name: str, used_by: str) -> list[Missing]:
    if env.get(name):
        return []
    return [
        Missing(
            Level.STOP,
            f"{name} is not set. {used_by} needs it.",
            f"put {name}=<your key> in {get_project_root() / '.env'}",
        )
    ]


def package(name: str, used_by: str) -> list[Missing]:
    if importlib.util.find_spec(name) is not None:
        return []
    return [
        Missing(
            Level.STOP,
            f"The Python package {name} is not installed. {used_by} needs it.",
            "start with `make server`, which installs the server's packages",
        )
    ]


def program(name: str, used_by: str, fix: str) -> list[Missing]:
    if shutil.which(name):
        return []
    return [Missing(Level.STOP, f"The program {name} is not on PATH. {used_by} needs it.", fix)]


def uv(used_by: str) -> list[Missing]:
    return program(
        "uv", used_by, "install it: https://docs.astral.sh/uv/getting-started/installation/"
    )


def environment(project: Path, used_by: str, size: str = "") -> list[Missing]:
    if (project / ".venv").is_dir():
        return []
    return [
        Missing(
            Level.NOTE,
            f"{used_by} runs in its own Python environment, which is not installed yet. "
            f"The first start installs it{f' ({size})' if size else ''}.",
            f"to do it beforehand: uv sync --project {project}",
        )
    ]


@cache
def _has_gpu() -> bool:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "all").strip() in ("", "-1"):
        return False
    try:
        listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return listed.returncode == 0 and "GPU" in listed.stdout


def gpu(used_by: str) -> list[Missing]:
    if _has_gpu():
        return []
    return [
        Missing(
            Level.STOP,
            f"No NVIDIA GPU can be used. {used_by} needs one.",
            "make `nvidia-smi -L` list a GPU (install the driver) and do not set "
            "CUDA_VISIBLE_DEVICES to nothing",
        )
    ]


def file(path: Path, lost: str, fix: str, level: Level = Level.WARN) -> list[Missing]:
    if path.is_file() and path.stat().st_size:
        return []
    return [Missing(level, f"{path} is missing. {lost}", fix)]


def _hub_cache() -> Path:
    home = env.path("HF_HOME") or env.path("XDG_CACHE_HOME", Path.home() / ".cache") / "huggingface"
    return env.path("HF_HUB_CACHE") or env.path("HUGGINGFACE_HUB_CACHE") or home / "hub"


def hub_model(model: str, used_by: str, download_gb: float | None = None) -> list[Missing]:
    if Path(model).expanduser().is_dir():
        return []
    if model.startswith(("/", "~", ".", "models/")):
        return [
            Missing(
                Level.STOP,
                f"The model folder {model} does not exist. {used_by} needs it.",
                "copy the model there, or name a Hugging Face model in the pipeline file",
            )
        ]
    snapshots = _hub_cache() / f"models--{model.replace('/', '--')}" / "snapshots"
    if any(snapshots.glob("*/*.safetensors")) or any(snapshots.glob("*/*.bin")):
        return []
    size = f" ({download_gb:g} GB)" if download_gb else ""
    offline = any(
        env.get(name).lower() in ("1", "true", "yes", "on")
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )
    if offline:
        return [
            Missing(
                Level.STOP,
                f"The model {model} is not downloaded, and downloads are turned off. {used_by} needs it.",
                "unset HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE for the first start",
            )
        ]
    return [
        Missing(
            Level.NOTE,
            f"The model {model} is not downloaded yet. The first start downloads it{size}.",
            f"to do it beforehand: uvx hf download {model}",
        )
    ]


def hub_file(repo: str, name: str, used_by: str, download_gb: float) -> list[Missing]:
    if any((_hub_cache() / f"models--{repo.replace('/', '--')}" / "snapshots").glob(f"*/{name}")):
        return []
    return [
        Missing(
            Level.NOTE,
            f"{used_by} has not downloaded {name} yet. The first start downloads it ({download_gb:g} GB).",
            f"to do it beforehand: uvx hf download {repo} {name}",
        )
    ]
