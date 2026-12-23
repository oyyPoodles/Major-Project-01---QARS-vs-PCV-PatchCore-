"""Device selection with CUDA when available and CPU fallback (torch optional)."""

from __future__ import annotations


def get_device(preference: str = "auto") -> str:
    """Return "cuda" or "cpu".

    ``preference``: "auto" (CUDA if available), "cuda" (error if unavailable) or "cpu".
    Works without torch installed (always "cpu").
    """
    preference = preference.lower()
    if preference not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"Unknown device preference: {preference}")
    if preference == "cpu":
        return "cpu"
    try:
        import torch

        available = torch.cuda.is_available()
    except ImportError:
        available = False
    if preference == "cuda" and not available:
        raise RuntimeError("CUDA requested but not available.")
    return "cuda" if available else "cpu"


def describe_device() -> dict:
    info = {"device": get_device("auto"), "torch": None, "cuda_device_name": None}
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info
