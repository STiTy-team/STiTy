import os
import subprocess
from functools import cache

from core.utils.paths import get_project_root


def _git(*command: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(get_project_root()), *command],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    return done.stdout.strip()


@cache
def server_build() -> str:
    """The commit this server runs, with `+` when its files were edited since; `unknown` without git."""
    given = os.environ.get("STITY_BUILD", "").strip()
    if given:
        return given[:40]
    try:
        edited = _git("status", "--porcelain", "--untracked-files=no", "--", "core", "server", "configs")
        return _git("rev-parse", "--short=8", "HEAD") + ("+" if edited else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"
