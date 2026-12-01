"""Checkpoint pinning and registry checks for v3 extraction (schedule WP24).

The v3 spec (experiments/v3_extract/spec.yaml) pins every checkpoint: a
Hugging Face commit for hub models, a sha256 for birder's weights file. The
adapters load checkpoints three different ways (transformers by repo name,
open_clip by `hf-hub:` name or a pretrained tag that resolves to a hub repo,
birder from a file it downloads into `models/`), and open_clip has no
revision argument. So pins are enforced the same way for all of them, BEFORE
loading:

  hub models   the hub must be offline (HF_HUB_OFFLINE=1, set before
               huggingface_hub is first imported), and the local cache must
               hold the pinned commit as the revision `main` resolves to.
               Offline, every library resolves `main` from the cache, so it
               can only load the pinned commit.
  birder       the weights file must exist with the pinned sha256, so birder
               finds it and never downloads.

`check_registry` also confirms that the registry entry loads what the spec
says (checkpoint names, architecture, birder's native size), so the spec and
the code cannot drift apart silently.
"""
from __future__ import annotations

import hashlib
import os


class PinError(RuntimeError):
    """A checkpoint is not the one pinned in the spec. Nothing is loaded."""


def hub_cache_dir() -> str:
    from huggingface_hub import constants
    return constants.HF_HUB_CACHE


def hub_offline() -> bool:
    from huggingface_hub import constants
    return bool(constants.HF_HUB_OFFLINE)


def _repo_dir(repo: str) -> str:
    return os.path.join(hub_cache_dir(), "models--" + repo.replace("/", "--"))


def cached_main(repo: str) -> str | None:
    """The commit the local cache resolves `main` to, or None."""
    ref = os.path.join(_repo_dir(repo), "refs", "main")
    if not os.path.isfile(ref):
        return None
    with open(ref, encoding="utf-8") as fh:
        return fh.read().strip()


def sha256_file(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest().upper()


def check_pin(name: str, spec: dict, repo_root: str,
              birder_models_dir: str, require_offline: bool = True) -> dict:
    """Stop unless backbone `name` will load exactly its pinned checkpoint.

    `spec` is spec.yaml's `backbones[name]`. Returns what was verified, for
    the manifest."""
    has_rev, has_sha = "revision" in spec, "weights_sha256" in spec
    if has_rev == has_sha:
        raise PinError(f"{name}: the spec must pin exactly one of revision "
                       f"or weights_sha256")
    if has_rev:
        repo, want = spec["hub_repo"], spec["revision"]
        if require_offline and not hub_offline():
            raise PinError(f"{name}: the Hugging Face hub is online; set "
                           f"HF_HUB_OFFLINE=1 before anything imports "
                           f"huggingface_hub, so only the cache is used")
        got = cached_main(repo)
        if got is None:
            raise PinError(f"{name}: {repo} is not in the cache "
                           f"({_repo_dir(repo)})")
        if got != want:
            raise PinError(f"{name}: cache resolves {repo} main to {got}, "
                           f"spec pins {want}")
        snap = os.path.join(_repo_dir(repo), "snapshots", want)
        if not os.path.isdir(snap):
            raise PinError(f"{name}: no snapshot for {want} in the cache")
        return {"hub_repo": repo, "revision": want, "cache_main": got,
                "offline": hub_offline()}
    path = os.path.join(repo_root, birder_models_dir, spec["weights_file"])
    if not os.path.isfile(path):
        raise PinError(f"{name}: weights file missing: {path} (it would be "
                       f"downloaded; nothing is downloaded during a run)")
    got = sha256_file(path)
    if got != spec["weights_sha256"].upper():
        raise PinError(f"{name}: {path} sha256 {got}, spec pins "
                       f"{spec['weights_sha256']}")
    return {"weights_file": spec["weights_file"], "weights_sha256": got}


def check_registry(name: str, spec: dict, adapter) -> None:
    """Stop unless the registry entry loads what the spec describes."""
    cls = {"open_clip": "OpenClipAdapter", "dinov2": "DINOv2Adapter",
           "dinov3": "DINOv3Adapter", "siglip2": "Siglip2Adapter",
           "birder": "BirderAdapter"}
    problems = []
    if adapter.name != name:
        problems.append(f"adapter name {adapter.name!r}")
    if type(adapter).__name__ != cls.get(spec["adapter"]):
        problems.append(f"adapter class {type(adapter).__name__} for spec "
                        f"adapter {spec['adapter']!r}")
    if spec["adapter"] == "birder":
        if adapter.net_name != spec["arch"]:
            problems.append(f"birder net {adapter.net_name!r}")
        if adapter.default_checkpoint != spec["checkpoint"]:
            problems.append(f"birder checkpoint {adapter.default_checkpoint!r}")
        if adapter.default_size != spec["size"]:
            problems.append(f"birder native size {adapter.default_size}")
        if adapter.checkpoint_by_size:
            problems.append("birder checkpoint_by_size must be empty in v3")
        if spec["weights_file"] != spec["checkpoint"] + ".pt":
            problems.append(f"weights_file {spec['weights_file']!r}")
    else:
        if adapter.checkpoint != spec["checkpoint"]:
            problems.append(f"checkpoint {adapter.checkpoint!r}")
        if spec["adapter"] == "open_clip" and adapter.arch != spec["arch"]:
            problems.append(f"arch {adapter.arch!r}")
        hub = spec["checkpoint"].removeprefix("hf-hub:")
        if "/" in hub and hub != spec["hub_repo"]:
            problems.append(f"hub_repo {spec['hub_repo']!r} vs checkpoint")
    if problems:
        raise PinError(f"{name}: registry does not match the spec: "
                       + "; ".join(problems))