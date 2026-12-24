# Copyright The Kubeflow Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for restoring workspace snapshots on the local backends.

The parity test runs the Kubernetes bootstrap and the local activation script with bash and
checks that the training command sees the same tree, working directory and environment.
"""

from dataclasses import replace
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest

from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.backends import local_workspace as local
from kubeflow.trainer.workspace import _extract, bootstrap, constants, packager
from kubeflow.trainer.workspace.types import (
    UnsafePathError,
    WorkspaceError,
    WorkspaceRef,
    WorkspaceSnapshot,
)

requires_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is required")

PROJECT = {
    "train.py": "import helpers\n",
    "helpers/__init__.py": "VALUE = 42\n",
    "configs/train.yaml": "lr: 0.1\n",
}

# Prints what the training command sees once the workspace is entered.
PROBE = (
    'echo "pwd=$(pwd -P)"; '
    'echo "pythonpath=$PYTHONPATH"; '
    'echo "dir=$KUBEFLOW_WORKSPACE_DIR"; '
    "python3 -c 'import helpers; print(\"value=\", helpers.VALUE)'"
)


@pytest.fixture
def snapshot(tmp_path: Path) -> WorkspaceSnapshot:
    project = tmp_path / "project"
    for rel_path, content in PROJECT.items():
        (project / rel_path).parent.mkdir(parents=True, exist_ok=True)
        (project / rel_path).write_text(content)
    return packager.pack(project)


def tree(root: Path) -> dict[str, str]:
    """Map every file under ``root`` to its content."""
    return {
        path.relative_to(root).as_posix(): path.read_text()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def run_bash(script: str, env: dict[str, str], cwd: Path) -> dict[str, str]:
    result = subprocess.run(
        ["bash", "-c", script], env=env, cwd=cwd, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if "=" in line]
    return dict(line.split("=", 1) for line in lines if not line.startswith("kubeflow-"))


def test_install_lays_out_the_job_dir_like_a_pod(
    tmp_path: Path, snapshot: WorkspaceSnapshot
) -> None:
    job_dir = tmp_path / "job"

    code_dir = local.install(snapshot, job_dir)

    assert code_dir == str((job_dir / "code").absolute())
    archive = job_dir / ".snapshot" / constants.ARCHIVE_FILENAME
    assert archive.read_bytes() == snapshot.archive
    assert Path(local.archive_path(job_dir)) == archive
    assert tree(Path(code_dir)) == PROJECT
    # Marker and lock sit next to the tree, as in the Pods.
    marker = Path(code_dir + _extract.MARKER_SUFFIX).read_text()
    assert marker.split()[0] == snapshot.sha256
    assert Path(code_dir + _extract.LOCK_SUFFIX).exists()


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="stale workspace of an earlier job is replaced",
            expected_status=SUCCESS,
            config={
                "stale_files": {
                    "code/old.py": "",
                    "code/helpers/__init__.py": "OLD",
                    "code.kubeflow-sha256": "0" * 64 + " old00",
                }
            },
        ),
        TestCase(
            name="archive that does not match its sha256",
            expected_status=FAILED,
            config={"sha256": "0" * 64},
            expected_error=WorkspaceError,
        ),
        TestCase(
            name="archive that is not a tar.gz",
            expected_status=FAILED,
            config={"archive": b"not an archive"},
            expected_error=WorkspaceError,
        ),
    ],
)
def test_install(test_case: TestCase, tmp_path: Path, snapshot: WorkspaceSnapshot) -> None:
    print("Executing test:", test_case.name)

    job_dir = tmp_path / "job"
    for rel_path, content in test_case.config.get("stale_files", {}).items():
        (job_dir / rel_path).parent.mkdir(parents=True, exist_ok=True)
        (job_dir / rel_path).write_text(content)
    archive = test_case.config.get("archive", snapshot.archive)
    sha256 = test_case.config.get("sha256", snapshot.sha256)
    if "archive" in test_case.config:
        sha256 = hashlib.sha256(archive).hexdigest()
    snapshot = replace(snapshot, archive=archive, sha256=sha256)

    try:
        code_dir = local.install(snapshot, job_dir)
        assert test_case.expected_status == SUCCESS
        assert code_dir == str((job_dir / "code").absolute())
        assert tree(Path(code_dir)) == PROJECT
    except Exception as e:
        assert type(e) is test_case.expected_error
        assert not (job_dir / "code").exists()

    print("test execution complete")


def test_install_reports_unsafe_archive(tmp_path: Path, snapshot: WorkspaceSnapshot) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo("../escape.py")
        tar.addfile(info, io.BytesIO(b""))
    archive = buffer.getvalue()
    unsafe = replace(snapshot, archive=archive, sha256=hashlib.sha256(archive).hexdigest())

    with pytest.raises(UnsafePathError):
        local.install(unsafe, tmp_path / "job")
    assert not (tmp_path / "escape.py").exists()


@requires_bash
@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(name="no PYTHONPATH", config={}),
        TestCase(name="existing PYTHONPATH", config={"PYTHONPATH": "/opt/lib"}),
    ],
)
def test_activate_script_matches_the_kubernetes_bootstrap(
    test_case: TestCase, tmp_path: Path, snapshot: WorkspaceSnapshot
) -> None:
    """The training command sees the same files, cwd, PYTHONPATH and env on every backend."""
    print("Executing test:", test_case.name)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("python", "python3"):
        (bin_dir / name).write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        (bin_dir / name).chmod(0o755)
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        # Keep __pycache__ out of the trees compared below.
        "PYTHONDONTWRITEBYTECODE": "1",
        **test_case.config,
    }

    # Kubernetes: the store mounts the archive, the bootstrap extracts and enters it.
    pod_root = Path(os.path.realpath(tmp_path)) / "pod"
    (pod_root / ".snapshot").mkdir(parents=True)
    (pod_root / ".snapshot" / constants.ARCHIVE_FILENAME).write_bytes(snapshot.archive)
    ref = WorkspaceRef(
        store="configmap",
        sha256=snapshot.sha256,
        location="x",
        extra={constants.SUBMISSION_EXTRA_KEY: "abc12"},
    )
    pod_script = bootstrap.render(
        ref, mount_path=str(pod_root / ".snapshot"), workdir=str(pod_root / "code")
    )
    pod = run_bash(pod_script + PROBE, env, tmp_path)

    # Local backends: the SDK extracts on the host, the script enters it.
    job_root = Path(os.path.realpath(tmp_path)) / "job"
    code_dir = local.install(snapshot, job_root)
    job = run_bash(local.activate_script(code_dir, snapshot.sha256) + PROBE, env, tmp_path)

    assert tree(pod_root / "code") == tree(job_root / "code")
    assert job == {key: value.replace("/pod", "/job") for key, value in pod.items()}
    assert job["pwd"] == code_dir
    expected_path = code_dir + (f":{test_case.config['PYTHONPATH']}" if test_case.config else "")
    assert job["pythonpath"] == expected_path
    assert job["value"] == " 42"

    print("test execution complete")


@requires_bash
def test_activate_script_quotes_the_workspace_dir(tmp_path: Path) -> None:
    workspace_dir = tmp_path / "it's a $HOME dir"
    workspace_dir.mkdir()

    script = local.activate_script(str(workspace_dir), "a" * 64)
    result = run_bash(
        script + 'echo "pwd=$(pwd)"; echo "sha=$KUBEFLOW_WORKSPACE_SHA256"', {}, tmp_path
    )

    assert result == {"pwd": str(workspace_dir), "sha": "a" * 64}


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(name="valid archive", expected_status=SUCCESS, config={}),
        TestCase(
            name="sha256 mismatch",
            expected_status=FAILED,
            config={"sha256": "0" * 64},
            expected_error=WorkspaceError,
        ),
        TestCase(
            name="destination is not empty",
            expected_status=FAILED,
            config={"dest_files": {"notes.txt": ""}},
            expected_error=ValueError,
        ),
        TestCase(
            name="truncated archive",
            expected_status=FAILED,
            config={"truncate": True},
            expected_error=WorkspaceError,
        ),
    ],
)
def test_restore(test_case: TestCase, tmp_path: Path, snapshot: WorkspaceSnapshot) -> None:
    print("Executing test:", test_case.name)

    archive = snapshot.archive[:20] if test_case.config.get("truncate") else snapshot.archive
    sha256 = test_case.config.get("sha256", hashlib.sha256(archive).hexdigest())
    dest = tmp_path / "restored"
    for rel_path, content in test_case.config.get("dest_files", {}).items():
        dest.mkdir(exist_ok=True)
        (dest / rel_path).write_text(content)

    try:
        restored = local.restore(archive, sha256, dest)
        assert test_case.expected_status == SUCCESS
        assert restored == snapshot
        assert restored.archive == snapshot.archive
        assert tree(dest) == PROJECT
    except Exception as e:
        assert type(e) is test_case.expected_error
        # Nothing is written, not even next to the files already there.
        assert not dest.exists() or tree(dest) == test_case.config.get("dest_files", {})

    print("test execution complete")
