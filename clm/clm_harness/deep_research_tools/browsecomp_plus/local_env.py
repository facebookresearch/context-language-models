# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A local-subprocess environment for ClmAgent.

ClmAgent uses three environment calls: ``exec(command, timeout_sec)``,
``upload_file(local, remote)`` and ``download_file(remote, local)``. This class
backs them with ``bash -c`` in a per-question working directory on the same
machine, so no container runtime is needed. The agent's commands run with the
runner's user permissions; run it inside a container or VM if that matters.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from pathlib import Path

from harbor.environments.base import ExecResult


class LocalBashEnvironment:
    def __init__(self, workdir: str | Path, env: dict[str, str] | None = None,
                 default_timeout: int = 120) -> None:
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.env = dict(os.environ)
        if env:
            self.env.update(env)
        self.default_timeout = default_timeout

    async def exec(self, command: str, timeout_sec: int | None = None, **_: object) -> ExecResult:
        return await asyncio.to_thread(self._exec_sync, command,
                                       timeout_sec or self.default_timeout)

    def _exec_sync(self, command: str, timeout_sec: int) -> ExecResult:
        try:
            p = subprocess.run(["bash", "-c", command], cwd=str(self.workdir), env=self.env,
                               capture_output=True, text=True, errors="replace",
                               timeout=timeout_sec)
            return ExecResult(stdout=p.stdout, stderr=p.stderr, return_code=p.returncode)
        except subprocess.TimeoutExpired as e:
            out, err = e.stdout or "", e.stderr or ""
            if isinstance(out, bytes):
                out = out.decode("utf-8", "replace")
            if isinstance(err, bytes):
                err = err.decode("utf-8", "replace")
            return ExecResult(stdout=out,
                              stderr=(err + f"\n[command timed out after {timeout_sec}s]").strip(),
                              return_code=124)

    async def upload_file(self, local_path: str, remote_path: str) -> None:
        Path(remote_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path, remote_path)

    async def download_file(self, remote_path: str, local_path: str) -> None:
        shutil.copyfile(remote_path, local_path)

    async def upload_dir(self, local_path: str, remote_path: str) -> None:
        dst = Path(remote_path)
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_path, dst)
