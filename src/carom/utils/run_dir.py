"""Run directories with everything needed to reproduce a run."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import json
import platform
import socket
import subprocess
from importlib import metadata
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf


def _git_hash() -> str:
    """Commit hash of the code being run, or ``unknown`` outside a git checkout."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True, timeout=10)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def environment_info() -> dict[str, object]:
    """Python, torch, CUDA, and GPU details."""
    cuda = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else "none",
        "gpu_count": torch.cuda.device_count(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
    }


def create_run_dir(root: Path, name: str, cfg: DictConfig) -> Path:
    """Create ``root/name`` and write config, git hash, environment, and package list."""
    run_dir = Path(root) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / "config.yaml")
    (run_dir / "git_hash.txt").write_text(_git_hash() + "\n")
    (run_dir / "env_info.json").write_text(json.dumps(environment_info(), indent=2) + "\n")
    # one "name==version" line per installed package, in sorted order
    pkgs = []
    for dist in metadata.distributions():
        pkgs.append(f"{dist.metadata['Name']}=={dist.version}")
    pkgs.sort()
    (run_dir / "requirements-freeze.txt").write_text("\n".join(pkgs) + "\n")
    return run_dir
