"""Runtime validation of the PyTorch / CUDA / Anomalib environment.

Never assumes CUDA works: every check is executed and its outcome recorded.
"""

from __future__ import annotations

import subprocess
import time
from typing import Optional

MIN_TORCH = (2, 10)          # anomalib 2.9.1 requirement
EXPECTED = {"anomalib": "2.9.1", "timm": "1.0.32"}


def _version_tuple(v: str) -> tuple[int, int]:
    parts = v.split("+")[0].split(".")
    return int(parts[0]), int(parts[1])


def configure_precision(allow_tf32: bool = False) -> dict:
    """Disable TF32 by default so Ampere+ GPUs compute in full FP32 like T4/CPU."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    return {"cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32}


def nvidia_smi() -> Optional[str]:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def check_environment(require_cuda: bool = False) -> dict:
    """Returns {"ok": bool, "checks": [...], "info": {...}}."""
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str = "", required: bool = True) -> None:
        checks.append({"check": name, "ok": bool(ok), "required": required, "detail": detail})

    info: dict = {}
    try:
        import torch

        info["torch"] = torch.__version__
        add("torch >= 2.10", _version_tuple(torch.__version__) >= MIN_TORCH, torch.__version__)
    except ImportError as e:
        add("torch import", False, repr(e))
        return {"ok": False, "checks": checks, "info": info}
    for pkg, want in EXPECTED.items():
        try:
            mod = __import__(pkg)
            have = getattr(mod, "__version__", "?")
            info[pkg] = have
            add(f"{pkg} == {want}", have == want, have, required=(pkg == "anomalib"))
        except ImportError as e:
            add(f"{pkg} import", False, repr(e))
    try:
        from anomalib.models.image.patchcore.torch_model import PatchcoreModel  # noqa: F401

        add("anomalib PatchcoreModel import", True)
    except Exception as e:  # noqa: BLE001
        add("anomalib PatchcoreModel import", False, repr(e))

    cuda = torch.cuda.is_available()
    info.update({"cuda_available": cuda, "torch_cuda_build": torch.version.cuda,
                 "nvidia_smi": nvidia_smi()})
    add("torch built with CUDA", torch.version.cuda is not None, str(torch.version.cuda), required=require_cuda)
    add("CUDA available", cuda, "" if cuda else "torch.cuda.is_available() is False", required=require_cuda)
    if cuda:
        props = torch.cuda.get_device_properties(0)
        info.update({"gpu_name": props.name, "gpu_total_mb": props.total_memory / 2 ** 20,
                     "compute_capability": f"{props.major}.{props.minor}",
                     "device_count": torch.cuda.device_count(),
                     "cudnn": torch.backends.cudnn.version()})
        try:
            g = torch.Generator().manual_seed(0)
            a, b = torch.randn(1024, 1536, generator=g), torch.randn(1536, 2048, generator=g)
            configure_precision(False)
            t0 = time.perf_counter()
            c_gpu = (a.cuda() @ b.cuda()).cpu()
            torch.cuda.synchronize()
            rel = float((c_gpu - a @ b).abs().max() / (a @ b).abs().max())
            add("CUDA matmul matches CPU (FP32, rel err < 1e-4)", rel < 1e-4, f"rel_err={rel:.2e}")
            info["cuda_matmul_s"] = time.perf_counter() - t0
            x = torch.randn(2, 3, 64, 64, device="cuda")
            conv = torch.nn.Conv2d(3, 8, 3).cuda()
            add("CUDA conv2d (cuDNN) runs", torch.isfinite(conv(x)).all().item())
        except Exception as e:  # noqa: BLE001
            add("CUDA kernels execute", False, repr(e))
    ok = all(c["ok"] for c in checks if c["required"])
    return {"ok": ok, "checks": checks, "info": info}
