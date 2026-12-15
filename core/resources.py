"""Resource path resolution compatible with source runs and PyInstaller bundles."""

from pathlib import Path
import sys


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller frozen bundle."""
    return bool(getattr(sys, "frozen", False) or hasattr(sys, "_MEIPASS"))


def project_root() -> Path:
    """Return the repository root (source) or bundle base directory (frozen)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass is not None:
        return Path(meipass)
    return Path(__file__).resolve().parents[1]


def resource_path(relative_path: str | Path) -> Path:
    """Resolve a relative asset or model path in both source and frozen runs.

    Inside a PyInstaller bundle, ``sys._MEIPASS`` is checked first, followed by
    the directory containing ``sys.executable`` as a sibling fallback.
    """
    rel = Path(relative_path)
    if rel.is_absolute():
        return rel
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass is not None:
        bundled = Path(meipass) / rel
        if bundled.exists():
            return bundled
        sibling = Path(sys.executable).resolve().parent / rel
        if sibling.exists():
            return sibling
        return bundled
    return Path(__file__).resolve().parents[1] / rel
