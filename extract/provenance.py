"""What a run records about itself: code, libraries, hardware, file hashes.

Core helpers for v3 onwards (schedule WP24). WP8/WP9 kept equivalents inside
their entry scripts (run_extract.py, run_wp9.py), which stay as they were at
the `wp10-complete` tag.
"""
from __future__ import annotations

import hashlib
import importlib
import subprocess


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_state(cwd: str | None = None) -> dict:
    """Commit, and whether the tree is dirty INCLUDING untracked files
    (`git diff HEAD` alone cannot see a new file nobody has added). A dirty
    tree is recorded with its diff and status lines, not just a flag."""
    def run(*a):
        return subprocess.check_output(["git", *a], text=True, cwd=cwd,
                                       stderr=subprocess.DEVNULL)
    try:
        commit = run("rev-parse", "HEAD").strip()
        status = [ln for ln in run("status", "--porcelain").splitlines()
                  if ln.strip()]
        diff = run("diff", "HEAD")
    except Exception:                                  # noqa: BLE001
        return {"commit": None, "dirty": None, "status": None, "diff": None}
    return {"commit": commit, "dirty": bool(status), "status": status,
            "diff": diff if diff.strip() else None}


def versions() -> dict:
    """Versions of everything that can change pixels or numbers."""
    out = {}
    for name, mod in (("torch", "torch"), ("numpy", "numpy"),
                      ("Pillow", "PIL"), ("opencv", "cv2"),
                      ("open_clip", "open_clip"),
                      ("transformers", "transformers"), ("birder", "birder"),
                      ("timm", "timm"), ("huggingface_hub", "huggingface_hub"),
                      ("pyyaml", "yaml")):
        try:
            out[name] = str(getattr(importlib.import_module(mod),
                                    "__version__", "?"))
        except Exception:                              # noqa: BLE001
            out[name] = None
    try:
        import torch
        out["cuda"] = torch.version.cuda
        out["cudnn"] = torch.backends.cudnn.version()
    except Exception:                                  # noqa: BLE001
        pass
    return out


def device_info(dev) -> dict:
    import torch
    if dev.type != "cuda":
        return {"device": str(dev)}
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    p = torch.cuda.get_device_properties(i)
    return {"device": str(dev), "name": p.name,
            "memory_gb": round(p.total_memory / 2**30, 1),
            "capability": f"{p.major}.{p.minor}"}