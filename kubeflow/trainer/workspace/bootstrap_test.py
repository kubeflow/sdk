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

"""Unit tests for the workspace bootstrap.

The rendered snippet is executed with bash against a real archive, alone and in front of the
SDK's own training command, to prove that it extracts, verifies and sets up the environment.
"""

import ast
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest

from kubeflow.test.common import TestCase
from kubeflow.trainer.constants import constants as trainer_constants
from kubeflow.trainer.workspace import _extract, bootstrap, constants, packager
from kubeflow.trainer.workspace.types import WorkspaceRef

requires_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is required")

SHA256 = "a" * 64
SUBMISSION = "x7k2q"
EXTRA = {"submission": SUBMISSION}
RESTORED = "kubeflow-workspace: sha256="


@pytest.fixture
def snapshot_env(tmp_path: Path) -> dict:
    """Pack a small project, "mount" its archive and expose python/python3 on PATH."""
    project = tmp_path / "project"
    (project / "helpers").mkdir(parents=True)
    (project / "helpers" / "__init__.py").write_text("VALUE = 42\n")
    (project / "configs").mkdir()
    (project / "configs" / "train.yaml").write_text("lr: 0.1\n")
    snapshot = packager.pack(project)

    mount = tmp_path / "snapshot"
    mount.mkdir()
    (mount / constants.ARCHIVE_FILENAME).write_bytes(snapshot.archive)

    # The bootstrap calls "python3" (or "python"); point both at the test interpreter.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("python", "python3"):
        wrapper = bin_dir / name
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        wrapper.chmod(0o755)

    # A minimal environment: the snippet must not rely on anything the Pod would set.
    env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "HOME": str(tmp_path)}
    return {
        "ref": WorkspaceRef(
            store="configmap", sha256=snapshot.sha256, location="job-workspace", extra=EXTRA
        ),
        "mount": mount,
        "workdir": tmp_path / "code",
        "env": env,
        "tmp_path": tmp_path,
    }


def run_bash(script: str, env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-c", script], env=env, cwd=cwd, capture_output=True, text=True, timeout=60
    )


def render(snapshot_env: dict) -> str:
    return bootstrap.render(
        snapshot_env["ref"],
        mount_path=str(snapshot_env["mount"]),
        workdir=str(snapshot_env["workdir"]),
    )


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(name="uppercase sha256", config={"sha256": "A" * 64}),
        TestCase(name="short sha256", config={"sha256": "abc"}),
        TestCase(name="sha256 with shell code", config={"sha256": "a" * 63 + "'"}),
        TestCase(name="relative mount path", config={"mount_path": "workspace/.snapshot"}),
        TestCase(name="mount path with a space", config={"mount_path": "/work space"}),
        TestCase(name="workdir with command substitution", config={"workdir": "/w/$(id)"}),
        TestCase(name="workdir with a quote", config={"workdir": "/w/'x"}),
        # The restored directory is read back by line: no whitespace or newline anywhere.
        TestCase(name="sha256 with a trailing newline", config={"sha256": SHA256 + "\n"}),
        TestCase(name="workdir with a trailing newline", config={"workdir": "/w/code\n"}),
        TestCase(name="workdir with a newline", config={"workdir": "/w/a\nb"}),
        TestCase(name="workdir with a tab", config={"workdir": "/w/a\tb"}),
        TestCase(name="mount path with a trailing newline", config={"mount_path": "/m\n"}),
        TestCase(name="missing submission id", config={"extra": {}}),
        TestCase(name="empty submission id", config={"extra": {"submission": ""}}),
        TestCase(name="uppercase submission id", config={"extra": {"submission": "ABC"}}),
        TestCase(name="submission id too long", config={"extra": {"submission": "a" * 17}}),
        TestCase(name="submission id with a dash", config={"extra": {"submission": "a-b"}}),
        TestCase(name="submission id with a space", config={"extra": {"submission": "a b"}}),
        TestCase(
            name="submission id with a trailing newline",
            config={"extra": {"submission": "x7k2q\n"}},
        ),
    ],
)
def test_render_rejects_unsafe_input(test_case: TestCase) -> None:
    print("Executing test:", test_case.name)

    ref = WorkspaceRef(
        store="configmap",
        sha256=test_case.config.get("sha256", SHA256),
        location="x",
        extra=test_case.config.get("extra", EXTRA),
    )
    with pytest.raises(ValueError):
        bootstrap.render(
            ref,
            mount_path=test_case.config.get("mount_path", constants.SNAPSHOT_MOUNT_PATH),
            workdir=test_case.config.get("workdir", constants.DEFAULT_WORKSPACE_DIR),
        )

    print("test execution complete")


def test_render_is_self_contained() -> None:
    """The sha256, submission, archive path and default directory are literals."""
    snippet = bootstrap.render(
        WorkspaceRef(store="configmap", sha256=SHA256, location="x", extra=EXTRA),
        workdir="/home/mpiuser/workspace",
    )

    assert snippet.endswith("\n")
    assert (
        'export KUBEFLOW_WORKSPACE_DIR="${KUBEFLOW_WORKSPACE_DIR:-/home/mpiuser/workspace}"'
        in snippet
    )
    assert (
        '"/workspace/.snapshot/workspace.tar.gz" "$KUBEFLOW_WORKSPACE_DIR" '
        f'"{SHA256}" "{SUBMISSION}")\n' in snippet
    )
    # The directory actually used (maybe <dir>-<submission>) is read back from the program,
    # with IFS= so that no whitespace is stripped.
    assert "IFS= read -r KUBEFLOW_WORKSPACE_DIR < <(" in snippet
    assert '[ -n "$KUBEFLOW_WORKSPACE_DIR" ] || exit 1\nexport KUBEFLOW_WORKSPACE_DIR\n' in snippet
    assert 'cd "$KUBEFLOW_WORKSPACE_DIR" || exit 1' in snippet
    # Kubernetes expands $(VAR) in container commands; the snippet must not contain any.
    assert "$(" not in snippet


def test_restore_program_embeds_in_single_quotes() -> None:
    """The program is passed as python -c '...': a single quote would end the argument."""
    program = bootstrap._restore_program()
    with open(_extract.__file__) as f:
        source = f.read()

    assert "'" not in source
    assert "$(" not in source
    assert program in source
    assert f"-I -c '{program}' " in bootstrap.render(
        WorkspaceRef(store="configmap", sha256=SHA256, location="x", extra=EXTRA)
    )


def test_restore_program_runs_on_older_pythons() -> None:
    """The program must parse on Python 3.8, evaluate no subscripted annotations and only
    import the standard library, since training images may ship an older Python."""
    tree = ast.parse(bootstrap._restore_program(), feature_version=(3, 8))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            annotations = [node.returns] + [arg.annotation for arg in node.args.args]
            for annotation in filter(None, annotations):
                assert not isinstance(annotation, (ast.Subscript, ast.BinOp)), node.name
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name in sys.stdlib_module_names, alias.name
        if isinstance(node, ast.ImportFrom):
            assert node.module in sys.stdlib_module_names, node.module


@requires_bash
def test_bootstrap_restores_workspace(snapshot_env: dict) -> None:
    env = {**snapshot_env["env"], "PYTHONPATH": "/opt/site"}
    script = render(snapshot_env) + (
        'printf "cwd=%s\\n" "$PWD"\n'
        'printf "pythonpath=%s\\n" "$PYTHONPATH"\n'
        # Import from another directory, so only PYTHONPATH can resolve the module.
        'cd / && python -c "import helpers; print(\\"value=%d\\" % helpers.VALUE)"\n'
    )

    result = run_bash(script, env, cwd=snapshot_env["tmp_path"])

    assert result.returncode == 0, result.stderr
    workdir = snapshot_env["workdir"]
    assert f"{RESTORED}{snapshot_env['ref'].sha256} files=2 -> {workdir}\n" in result.stderr
    assert f"cwd={workdir}\n" in result.stdout
    assert f"pythonpath={workdir}:/opt/site\n" in result.stdout
    assert "value=42\n" in result.stdout
    assert (workdir / "configs" / "train.yaml").read_text() == "lr: 0.1\n"
    assert (
        Path(f"{workdir}.kubeflow-sha256").read_text()
        == f"{snapshot_env['ref'].sha256} {SUBMISSION}"
    )
    # The staging directory was renamed into place. Only the marker and the lock are left
    # next to it, and nothing was added inside it.
    assert sorted(p.name for p in workdir.parent.iterdir()) == [
        "bin",
        "code",
        "code.kubeflow-lock",
        "code.kubeflow-sha256",
        "project",
        "snapshot",
    ]
    assert sorted(p.name for p in workdir.iterdir()) == ["configs", "helpers"]


@requires_bash
def test_bootstrap_pythonpath_without_existing_value(snapshot_env: dict) -> None:
    script = render(snapshot_env) + 'printf "pythonpath=%s\\n" "$PYTHONPATH"\n'

    result = run_bash(script, snapshot_env["env"], cwd=snapshot_env["tmp_path"])

    assert result.returncode == 0, result.stderr
    assert f"pythonpath={snapshot_env['workdir']}\n" in result.stdout


@requires_bash
def test_bootstrap_honours_workspace_dir_override(snapshot_env: dict) -> None:
    override = snapshot_env["tmp_path"] / "custom dir"
    env = {**snapshot_env["env"], constants.WORKSPACE_DIR_ENV: str(override)}

    result = run_bash(render(snapshot_env) + "pwd\n", env, cwd=snapshot_env["tmp_path"])

    assert result.returncode == 0, result.stderr
    assert result.stdout.endswith(f"{override}\n")
    assert (override / "helpers" / "__init__.py").exists()
    assert not snapshot_env["workdir"].exists()


@requires_bash
def test_bootstrap_rejects_tampered_archive(snapshot_env: dict) -> None:
    archive = snapshot_env["mount"] / constants.ARCHIVE_FILENAME
    archive.write_bytes(archive.read_bytes() + b"\0")

    result = run_bash(
        render(snapshot_env) + "echo TRAINING STARTED\n",
        snapshot_env["env"],
        cwd=snapshot_env["tmp_path"],
    )

    assert result.returncode == 1
    assert f"sha256 mismatch: expected {snapshot_env['ref'].sha256}" in result.stderr
    assert "TRAINING STARTED" not in result.stdout
    assert not snapshot_env["workdir"].exists()


@requires_bash
def test_bootstrap_rejects_malicious_archive(snapshot_env: dict) -> None:
    """Even with a matching sha256, unsafe members are refused and nothing is installed."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo("../escaped.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    archive = buffer.getvalue()
    (snapshot_env["mount"] / constants.ARCHIVE_FILENAME).write_bytes(archive)
    snapshot_env["ref"] = WorkspaceRef(
        store="configmap",
        sha256=hashlib.sha256(archive).hexdigest(),
        location="x",
        extra=EXTRA,
    )

    result = run_bash(render(snapshot_env), snapshot_env["env"], cwd=snapshot_env["tmp_path"])

    assert result.returncode == 1
    assert "unsafe path" in result.stderr
    assert not snapshot_env["workdir"].exists()
    assert not (snapshot_env["tmp_path"] / "escaped.txt").exists()


@requires_bash
def test_bootstrap_fails_without_archive(snapshot_env: dict) -> None:
    (snapshot_env["mount"] / constants.ARCHIVE_FILENAME).unlink()

    result = run_bash(
        render(snapshot_env) + "echo TRAINING STARTED\n",
        snapshot_env["env"],
        cwd=snapshot_env["tmp_path"],
    )

    assert result.returncode == 1
    assert "Failed to restore the workspace snapshot" in result.stderr
    assert "TRAINING STARTED" not in result.stdout


@requires_bash
def test_bootstrap_fills_empty_directory(snapshot_env: dict) -> None:
    snapshot_env["workdir"].mkdir()

    result = run_bash(render(snapshot_env), snapshot_env["env"], cwd=snapshot_env["tmp_path"])

    assert result.returncode == 0, result.stderr
    assert (snapshot_env["workdir"] / "helpers" / "__init__.py").exists()


@requires_bash
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root can write anywhere")
def test_bootstrap_fails_on_read_only_parent(snapshot_env: dict) -> None:
    read_only = snapshot_env["tmp_path"] / "read-only"
    read_only.mkdir()
    read_only.chmod(0o555)
    env = {**snapshot_env["env"], constants.WORKSPACE_DIR_ENV: str(read_only / "code")}
    try:
        result = run_bash(render(snapshot_env), env, cwd=snapshot_env["tmp_path"])
    finally:
        read_only.chmod(0o755)

    assert result.returncode == 1
    assert "Failed to restore the workspace snapshot" in result.stderr
    assert str(read_only) in result.stderr


@requires_bash
def test_bootstrap_is_idempotent_and_safe_for_concurrent_processes(snapshot_env: dict) -> None:
    """Several processes of one Pod (e.g. MPI ranks) race; exactly one installs the tree."""
    script = render(snapshot_env)
    processes = [
        subprocess.Popen(
            ["bash", "-c", script],
            env=snapshot_env["env"],
            cwd=snapshot_env["tmp_path"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(8)
    ]
    outputs = [process.communicate(timeout=60) for process in processes]

    assert [process.returncode for process in processes] == [0] * 8, outputs
    # The lock serializes them: one extracts, the others find the marker and reuse the tree.
    assert sum("(reused)" in stderr for _, stderr in outputs) == 7, outputs
    assert not any("WARNING" in stderr for _, stderr in outputs), outputs
    assert not [p for p in snapshot_env["tmp_path"].iterdir() if p.name.startswith(".kubeflow")]

    # A container restart finds the marker and reuses the tree.
    rerun = run_bash(script, snapshot_env["env"], cwd=snapshot_env["tmp_path"])
    assert rerun.returncode == 0, rerun.stderr
    assert "(reused)" in rerun.stderr


@requires_bash
def test_bootstrap_composes_with_training_command(snapshot_env: dict) -> None:
    """Prepended to the SDK's bash -c training command, the user function can import the
    workspace modules and read its files."""
    func_code = (
        "def train():\n"
        "    from helpers import VALUE\n"
        "    print('value', VALUE, open('configs/train.yaml').read().strip())\n"
        "\n"
        "train()\n"
    )
    command = list(trainer_constants.DEFAULT_COMMAND)
    command[-1] = render(snapshot_env) + command[-1].format(
        func_code=func_code, func_file=str(snapshot_env["tmp_path"] / "entrypoint.py")
    )

    result = subprocess.run(
        command,
        env=snapshot_env["env"],
        cwd=snapshot_env["tmp_path"],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert "value 42 lr: 0.1" in result.stdout


# Printed by the user program after the bootstrap, to see what it ended up with.
REPORT = (
    'python -c \'import os, helpers; print(os.environ["KUBEFLOW_WORKSPACE_DIR"], '
    "os.getcwd(), helpers.VALUE, sorted(os.listdir()))'\n"
)


def run_twice_with_job_changes(workdir: Path, run, archive: Path) -> subprocess.CompletedProcess:
    """Restore, let the job change the tree, then restart the container."""
    first = run()
    assert first.returncode == 0, first.stderr
    (workdir / "helpers" / "__init__.py").write_text("VALUE = 7\n")
    (workdir / "checkpoint.pt").write_text("weights\n")
    return run()


def occupy_workdir(workdir: Path, run, archive: Path) -> subprocess.CompletedProcess:
    """Another job's snapshot already lives at the target, e.g. on a shared volume."""
    workdir.mkdir()
    (workdir / "other.py").write_text("other\n")
    Path(f"{workdir}.kubeflow-sha256").write_text("0" * 64)
    first = run()
    assert first.returncode == 0, first.stderr
    # A restart reuses the fallback directory instead of extracting again.
    return run()


def restore_by_other_submission(workdir: Path, run, archive: Path) -> subprocess.CompletedProcess:
    """Another submission of the very same snapshot already restored the target, and its
    job may have changed the tree since: it is not reused."""
    sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
    _extract.restore(str(archive), str(workdir), sha256, "other1")
    (workdir / "helpers" / "__init__.py").write_text("VALUE = 7\n")
    result = run()
    assert (workdir / "helpers" / "__init__.py").read_text() == "VALUE = 7\n"
    return result


@requires_bash
@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="first run",
            config={"scenario": None},
            expected_output={
                "fallback": False,
                "stderr": "files=3 -> {dir}\n",
                "value": "42",
                "listing": ["configs", "helpers", "settings.txt"],
            },
        ),
        TestCase(
            name="rerun after the job changed the tree keeps its changes",
            config={"scenario": run_twice_with_job_changes},
            expected_output={
                "fallback": False,
                "stderr": "1 archived files changed since the restore and are kept as they "
                "are: helpers/__init__.py\n",
                "value": "7",
                "listing": ["checkpoint.pt", "configs", "helpers", "settings.txt"],
            },
        ),
        TestCase(
            name="target holding another snapshot falls back to <dir>-<submission>",
            config={"scenario": occupy_workdir},
            expected_output={
                "fallback": True,
                "stderr": "-> {dir} (reused)\n",
                "value": "42",
                "listing": ["configs", "helpers", "settings.txt"],
                "untouched": {"listing": ["other.py"], "marker": "0" * 64},
            },
        ),
        TestCase(
            name="same snapshot restored by another submission falls back too",
            config={"scenario": restore_by_other_submission},
            expected_output={
                "fallback": True,
                "stderr": "files=3 -> {dir}\n",
                "value": "42",
                "listing": ["configs", "helpers", "settings.txt"],
                "untouched": {
                    "listing": ["configs", "helpers", "settings.txt"],
                    "marker": "{sha256} other1",
                },
            },
        ),
    ],
)
def test_pack_and_bootstrap_round_trip(test_case: TestCase, tmp_path: Path) -> None:
    """pack() a real project with secrets and symlinks, then restore it with the rendered
    bootstrap in bash, as a training container would."""
    print("Executing test:", test_case.name)

    project = tmp_path / "project"
    (project / "helpers").mkdir(parents=True)
    (project / "helpers" / "__init__.py").write_text("VALUE = 42\n")
    (project / "configs").mkdir()
    (project / "configs" / "train.yaml").write_text("lr: 0.1\n")
    (project / ".env").write_text("API_TOKEN=hunter2\n")
    # Innocent names for secret bytes: skipped like their target.
    os.symlink(".env", project / "config.txt")
    os.symlink("../.env", project / "configs" / "prod.env.yaml")
    # A link to a regular project file is shipped as that file.
    os.symlink("configs/train.yaml", project / "settings.txt")
    snapshot = packager.pack(project)

    assert snapshot.files == ["configs/train.yaml", "helpers/__init__.py", "settings.txt"]
    with tarfile.open(fileobj=io.BytesIO(snapshot.archive), mode="r:gz") as tar:
        contents = b"".join(tar.extractfile(m).read() for m in tar.getmembers())  # type: ignore[union-attr]
    assert b"hunter2" not in contents

    mount = tmp_path / "snapshot"
    mount.mkdir()
    (mount / constants.ARCHIVE_FILENAME).write_bytes(snapshot.archive)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("python", "python3"):
        (bin_dir / name).write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        (bin_dir / name).chmod(0o755)
    env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "HOME": str(tmp_path)}
    workdir = tmp_path / "code"
    ref = WorkspaceRef(store="configmap", sha256=snapshot.sha256, location="x", extra=EXTRA)
    script = bootstrap.render(ref, mount_path=str(mount), workdir=str(workdir)) + REPORT

    def run() -> subprocess.CompletedProcess:
        return run_bash(script, env, cwd=tmp_path)

    scenario = test_case.config["scenario"]
    archive = mount / constants.ARCHIVE_FILENAME
    result = scenario(workdir, run, archive) if scenario else run()

    expected = test_case.expected_output
    used = Path(f"{workdir}-{SUBMISSION}") if expected["fallback"] else workdir
    assert result.returncode == 0, result.stderr
    assert result.stderr.endswith(expected["stderr"].format(dir=used)), result.stderr
    # The user program sees the directory actually used, as cwd and in the environment.
    assert result.stdout == f"{used} {used} {expected['value']} {expected['listing']!r}\n"
    assert (used / "settings.txt").read_text() == "lr: 0.1\n"
    assert not (used / "settings.txt").is_symlink()
    assert Path(f"{used}.kubeflow-sha256").read_text() == f"{snapshot.sha256} {SUBMISSION}"
    if expected["fallback"]:
        # The original target, and the marker of whoever restored it, are untouched.
        untouched = expected["untouched"]
        assert sorted(p.name for p in workdir.iterdir()) == untouched["listing"]
        assert Path(f"{workdir}.kubeflow-sha256").read_text() == untouched["marker"].format(
            sha256=snapshot.sha256
        )

    print("test execution complete")


@requires_bash
def test_bootstrap_reports_tampered_files_without_reverting(snapshot_env: dict) -> None:
    """A restored tree is never modified again, even if the archive says otherwise."""
    script = render(snapshot_env) + "cat configs/train.yaml\n"
    first = run_bash(script, snapshot_env["env"], cwd=snapshot_env["tmp_path"])
    assert first.returncode == 0, first.stderr
    (snapshot_env["workdir"] / "configs" / "train.yaml").write_text("lr: 9\n")

    rerun = run_bash(script, snapshot_env["env"], cwd=snapshot_env["tmp_path"])

    assert rerun.returncode == 0, rerun.stderr
    assert rerun.stdout == "lr: 9\n"
    assert "kept as they are: configs/train.yaml" in rerun.stderr
