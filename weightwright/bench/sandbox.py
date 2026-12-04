"""Run model-written code in a locked-down Docker container (``docs/PLAN.md`` §5.3).

Generated code is untrusted. Every grader that executes it goes through ``DockerSandbox.run``, which starts a
container with:

- no network (``--network none``), all capabilities dropped, ``no-new-privileges``;
- a read-only root file system, a small ``/tmp`` tmpfs and an unprivileged user (``nobody``);
- memory, swap, CPU and process limits;
- only two host folders: the inputs read-only at ``/in`` and an output folder at ``/out``;
- the image named by its content digest (``repo@sha256:…``), so the grading environment is pinned.

The host's home folder, the data directory and the Windows drives are never mounted.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from weightwright.errors import WwError

NOBODY = "65534:65534"


@dataclass(frozen=True)
class SandboxLimits:
    memory: str = "4g"  # memory and memory+swap (no swap inside the container)
    cpus: float = 8.0
    pids: int = 1024
    tmpfs_mb: int = 1024
    wall_timeout_s: int = 6 * 3600  # whole container; per-test timeouts are the grader's job


@dataclass(frozen=True)
class DockerSandbox:
    image: str  # must be pinned: "<repo>@sha256:<digest>"
    limits: SandboxLimits = field(default_factory=SandboxLimits)
    docker: str = "docker"

    def __post_init__(self) -> None:
        if "@sha256:" not in self.image:
            raise WwError(
                f"sandbox image {self.image!r} is not pinned by digest",
                fix="name the image as <repo>@sha256:<digest> (see weightwright/bench/images.json)",
            )

    def command(
        self, in_dir: Path, out_dir: Path, argv: list[str], env: dict[str, str] | None = None
    ) -> list[str]:
        lim = self.limits
        cmd = [
            self.docker,
            "run",
            "--rm",
            "--network",
            "none",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--read-only",
            "--tmpfs",
            f"/tmp:rw,exec,nosuid,size={lim.tmpfs_mb}m",
            "--user",
            NOBODY,
            "--memory",
            lim.memory,
            "--memory-swap",
            lim.memory,
            "--cpus",
            str(lim.cpus),
            "--pids-limit",
            str(lim.pids),
            "-v",
            f"{in_dir}:/in:ro",
            "-v",
            f"{out_dir}:/out:rw",
            "-w",
            "/tmp",
            "-e",
            "HOME=/tmp",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
        ]
        for k, v in sorted((env or {}).items()):
            cmd += ["-e", f"{k}={v}"]
        # umask 0000: folders the container creates under /out stay removable by the host user (they are owned by
        # nobody; with the default umask the host could not delete files inside them).
        return [*cmd, self.image, "sh", "-c", 'umask 0000 && exec "$@"', "sh", *argv]

    def run(
        self, in_dir: Path, out_dir: Path, argv: list[str], log_path: Path, env: dict[str, str] | None = None
    ) -> dict[str, Any]:
        """Run ``argv`` in the container. Output files land in ``out_dir``; stdout and stderr go to ``log_path``."""
        if shutil.which(self.docker) is None:
            raise WwError(
                "docker is not installed in this environment",
                fix="install Docker Engine in WSL Ubuntu (docs/DEVELOPMENT.md, 'Sandbox for coding graders')",
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(out_dir, 0o777)  # the container runs as nobody
        cmd = self.command(in_dir.resolve(), out_dir.resolve(), argv, env)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        with open(log_path, "a", encoding="utf-8") as log:
            log.write("$ " + " ".join(cmd) + "\n")
            log.flush()
            try:
                proc = subprocess.run(
                    cmd, stdout=log, stderr=subprocess.STDOUT, timeout=self.limits.wall_timeout_s, check=False
                )
            except subprocess.TimeoutExpired as e:
                raise WwError(
                    f"sandbox run exceeded {self.limits.wall_timeout_s} s", fix=f"read {log_path}"
                ) from e
        return {"returncode": proc.returncode, "seconds": round(time.monotonic() - t0, 2), "argv": argv}

    def describe(self) -> dict[str, Any]:
        return {"image": self.image, "limits": asdict(self.limits), "user": NOBODY, "network": "none"}


def image_present(image: str, docker: str = "docker") -> bool:
    """True when the pinned image is already in the local store (no pull)."""
    if shutil.which(docker) is None:
        return False
    proc = subprocess.run(
        [docker, "image", "inspect", image], capture_output=True, text=True, timeout=60, check=False
    )
    return proc.returncode == 0


def pull_image(image: str, docker: str = "docker") -> dict[str, Any]:
    """Pull a digest-pinned image and return what Docker reports about it."""
    if "@sha256:" not in image:
        raise WwError(f"refusing to pull unpinned image {image!r}")
    proc = subprocess.run([docker, "pull", image], capture_output=True, text=True, timeout=3600, check=False)
    if proc.returncode != 0:
        raise WwError(f"docker pull {image} failed:\n{proc.stdout[-2000:]}{proc.stderr[-2000:]}")
    info = subprocess.run(
        [docker, "image", "inspect", image], capture_output=True, text=True, timeout=60, check=True
    )
    data = json.loads(info.stdout)[0]
    return {
        "image": image,
        "id": data.get("Id"),
        "repo_digests": data.get("RepoDigests"),
        "size": data.get("Size"),
    }
