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

"""In-process unit tests for the restore program that the bootstrap runs in the Pods.

bootstrap_test.py runs the same code through bash; these tests cover its branches directly.
"""

import errno
import os
from pathlib import Path

import pytest

from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.workspace import _extract, packager

PROJECT = {
    "train.py": "print(1)\n",
    "helpers/util.py": "VALUE = 1\n",
    "run.sh": "#!/bin/sh\n",
    # Named like the old in-tree marker and like the new sibling files: plain project files.
    ".kubeflow-workspace-sha256": "project file\n",
    "code.kubeflow-sha256": "project file\n",
}


SUBMISSION = "x7k2q"
OTHER_SUBMISSION = "p0m9z"


def make_archive(tmp_path: Path) -> tuple[str, str]:
    project = tmp_path / "project"
    for rel_path, content in PROJECT.items():
        path = project / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    (project / "run.sh").chmod(0o755)
    snapshot = packager.pack(project)
    archive_path = tmp_path / "workspace.tar.gz"
    archive_path.write_bytes(snapshot.archive)
    return str(archive_path), snapshot.sha256


def read_tree(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): p.read_text()
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.is_symlink()
    }


def prepare_restored(dest: Path, archive_path: str, sha256: str) -> None:
    _extract.restore(archive_path, str(dest), sha256, SUBMISSION)


def prepare_changed_by_job(dest: Path, archive_path: str, sha256: str) -> None:
    """A running rank (or anyone) changed the restored tree."""
    _extract.restore(archive_path, str(dest), sha256, SUBMISSION)
    (dest / "train.py").write_text("print(2)\n")
    (dest / "helpers" / "util.py").unlink()
    (dest / "helpers").rmdir()
    (dest / "run.sh").chmod(0o644)
    (dest / "checkpoint.pt").write_text("weights\n")
    # A directory swapped for a link that leaves the tree is reported, never read through.
    outside = dest.parent / "outside"
    outside.mkdir()
    (outside / "util.py").write_text("VALUE = 1\n")
    os.symlink(outside, dest / "helpers")


def prepare_foreign(dest: Path, archive_path: str, sha256: str) -> None:
    dest.mkdir()
    (dest / "other.py").write_text("other\n")


def prepare_foreign_with_marker(dest: Path, archive_path: str, sha256: str) -> None:
    """Another snapshot was restored at dest, e.g. by another job on a shared volume."""
    prepare_foreign(dest, archive_path, sha256)
    Path(f"{dest}{_extract.MARKER_SUFFIX}").write_text("0" * 64)


def prepare_foreign_and_fallback_restored(dest: Path, archive_path: str, sha256: str) -> None:
    prepare_foreign(dest, archive_path, sha256)
    _extract.restore(archive_path, str(dest), sha256, SUBMISSION)
    (Path(f"{dest}-{SUBMISSION}") / "train.py").write_text("changed\n")


def prepare_interrupted_fallback(dest: Path, archive_path: str, sha256: str) -> None:
    """A restore into <dest>-<sha12> died before writing the marker."""
    prepare_foreign(dest, archive_path, sha256)
    fallback = Path(f"{dest}-{SUBMISSION}")
    fallback.mkdir()
    (fallback / "train.py").write_text("partial")


def prepare_same_snapshot_other_submission(dest: Path, archive_path: str, sha256: str) -> None:
    """Another submission of the very same snapshot restored dest, e.g. on a shared volume."""
    _extract.restore(archive_path, str(dest), sha256, OTHER_SUBMISSION)


def prepare_sha_only_marker(dest: Path, archive_path: str, sha256: str) -> None:
    """A marker that records the digest but no submission never matches."""
    _extract.restore(archive_path, str(dest), sha256, SUBMISSION)
    Path(f"{dest}{_extract.MARKER_SUFFIX}").write_text(sha256)


def prepare_stale_marker(dest: Path, archive_path: str, sha256: str) -> None:
    """The marker survived but the directory was deleted."""
    Path(f"{dest}{_extract.MARKER_SUFFIX}").write_text(f"{sha256} {SUBMISSION}")


def prepare_empty(dest: Path, archive_path: str, sha256: str) -> None:
    dest.mkdir()


CHANGED_TREE = {
    # helpers/ is now a symlink, which read_tree does not follow.
    **{k: v for k, v in PROJECT.items() if k != "helpers/util.py"},
    "train.py": "print(2)\n",
    "checkpoint.pt": "weights\n",
}


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="fresh restore into a missing directory",
            config={"prepare": None},
            expected_output={"fallback": False, "reused": False},
        ),
        TestCase(
            name="existing empty directory is filled",
            config={"prepare": prepare_empty},
            expected_output={"fallback": False, "reused": False},
        ),
        TestCase(
            name="marker left without its directory is ignored",
            config={"prepare": prepare_stale_marker},
            expected_output={"fallback": False, "reused": False},
        ),
        TestCase(
            name="rerun with a matching marker reuses the tree",
            config={"prepare": prepare_restored},
            expected_output={"fallback": False, "reused": True},
        ),
        TestCase(
            name="rerun never modifies the tree and reports changed archived files",
            config={"prepare": prepare_changed_by_job},
            expected_output={
                "fallback": False,
                "reused": True,
                "changed": ["helpers/util.py", "run.sh", "train.py"],
                "tree": CHANGED_TREE,
            },
        ),
        TestCase(
            name="directory with other files is left alone, fallback is used",
            config={"prepare": prepare_foreign},
            expected_output={"fallback": True, "reused": False},
        ),
        TestCase(
            name="directory with another snapshot is left alone, fallback is used",
            config={"prepare": prepare_foreign_with_marker},
            expected_output={"fallback": True, "reused": False},
        ),
        TestCase(
            name="same snapshot restored by another submission is not reused",
            config={"prepare": prepare_same_snapshot_other_submission},
            expected_output={"fallback": True, "reused": False},
        ),
        TestCase(
            name="marker without the submission is not reused",
            config={"prepare": prepare_sha_only_marker},
            expected_output={"fallback": True, "reused": False},
        ),
        TestCase(
            name="fallback that already holds the snapshot is reused as is",
            config={"prepare": prepare_foreign_and_fallback_restored},
            expected_output={
                "fallback": True,
                "reused": True,
                "changed": ["train.py"],
                "tree": {**PROJECT, "train.py": "changed\n"},
            },
        ),
        TestCase(
            name="interrupted fallback restore is moved aside and redone",
            config={"prepare": prepare_interrupted_fallback},
            expected_output={"fallback": True, "reused": False},
        ),
    ],
)
def test_restore(test_case: TestCase, tmp_path: Path) -> None:
    print("Executing test:", test_case.name)

    archive_path, sha256 = make_archive(tmp_path)
    dest = tmp_path / "code"
    if test_case.config["prepare"] is not None:
        test_case.config["prepare"](dest, archive_path, sha256)
    before = read_tree(dest) if dest.is_dir() else None

    result = _extract.restore(archive_path, str(dest), sha256, SUBMISSION)

    expected = test_case.expected_output
    used = Path(f"{dest}-{SUBMISSION}") if expected["fallback"] else dest
    assert result == _extract.RestoreResult(
        str(used), len(PROJECT), expected["reused"], expected.get("changed", [])
    )
    assert read_tree(used) == expected.get("tree", PROJECT)
    if "tree" not in expected:
        assert os.stat(used / "run.sh").st_mode & 0o777 == 0o755
        assert os.stat(used / "train.py").st_mode & 0o777 == 0o644
    # The marker and the lock live next to the directory, never inside it.
    assert Path(f"{used}{_extract.MARKER_SUFFIX}").read_text() == f"{sha256} {SUBMISSION}"
    assert Path(f"{used}{_extract.LOCK_SUFFIX}").exists()
    if used != dest:
        assert read_tree(dest) == before
    # No staging directory, temporary file or moved-aside tree is left behind.
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".kubeflow")] == []

    print("test execution complete")


def test_restore_rejects_tampered_archive(tmp_path: Path) -> None:
    archive_path, sha256 = make_archive(tmp_path)
    Path(archive_path).write_bytes(Path(archive_path).read_bytes() + b"\0")

    with pytest.raises(_extract.IntegrityError, match="sha256 mismatch"):
        _extract.restore(archive_path, str(tmp_path / "code"), sha256, SUBMISSION)
    assert not (tmp_path / "code").exists()
    assert not Path(f"{tmp_path / 'code'}{_extract.MARKER_SUFFIX}").exists()


def test_restore_fills_mount_point_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty mount point cannot be renamed over; it is filled in place under the lock."""
    archive_path, sha256 = make_archive(tmp_path)
    dest = tmp_path / "code"
    dest.mkdir()

    def busy(src: str, dst: str) -> None:
        raise OSError(errno.EBUSY, "Device or resource busy", dst)

    monkeypatch.setattr(_extract.os, "rename", busy)
    result = _extract.restore(archive_path, str(dest), sha256, SUBMISSION)

    assert result == _extract.RestoreResult(str(dest), len(PROJECT), False, [])
    assert read_tree(dest) == PROJECT
    assert Path(f"{dest}{_extract.MARKER_SUFFIX}").read_text() == f"{sha256} {SUBMISSION}"


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(name="at the limits", config={"members": 3, "total": 1024 * 1024}),
        TestCase(
            name="too many members",
            expected_status=FAILED,
            config={"members": 4, "total": 0},
            expected_output="more than 3 members",
        ),
        TestCase(
            name="expands past the 1 MiB floor",
            expected_status=FAILED,
            config={"members": 1, "total": 1024 * 1024 + 1},
            expected_output="expands to more than 1048576 bytes",
        ),
        TestCase(
            name="expands past 64 times the archive",
            expected_status=FAILED,
            config={"members": 1, "total": 64 * 2 * 1024 * 1024 + 1, "archive": 2 * 1024 * 1024},
            expected_output="expands to more than 134217728 bytes",
        ),
    ],
)
def test_check_limits(test_case: TestCase, monkeypatch: pytest.MonkeyPatch) -> None:
    print("Executing test:", test_case.name)

    monkeypatch.setattr(_extract, "MAX_MEMBERS", 3)
    args = (test_case.config["members"], test_case.config["total"])
    archive_size = test_case.config.get("archive", 1024)
    if test_case.expected_status == SUCCESS:
        _extract.check_limits(*args, archive_size)
    else:
        with pytest.raises(_extract.LimitError, match=test_case.expected_output):
            _extract.check_limits(*args, archive_size)

    print("test execution complete")


def test_main_reports_restored_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """stdout carries only the directory, which the bootstrap reads; the log goes to stderr."""
    archive_path, sha256 = make_archive(tmp_path)
    dest = tmp_path / "code"

    assert _extract.main([archive_path, str(dest), sha256, SUBMISSION]) == 0
    captured = capsys.readouterr()
    assert captured.out == f"{dest}\n"
    assert captured.err == f"kubeflow-workspace: sha256={sha256} files=5 -> {dest}\n"

    assert _extract.main([archive_path, str(dest), sha256, SUBMISSION]) == 0
    captured = capsys.readouterr()
    assert captured.out == f"{dest}\n"
    assert captured.err.endswith(f"-> {dest} (reused)\n")

    # Changed archived files are reported, not reverted.
    (dest / "train.py").write_text("print(2)\n")
    assert _extract.main([archive_path, str(dest), sha256, SUBMISSION]) == 0
    captured = capsys.readouterr()
    assert captured.out == f"{dest}\n"
    assert "WARNING: kubeflow-workspace: 1 archived files changed" in captured.err
    assert captured.err.endswith("kept as they are: train.py\n")
    assert (dest / "train.py").read_text() == "print(2)\n"


def test_main_failure_prints_nothing_on_stdout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive_path, sha256 = make_archive(tmp_path)

    assert _extract.main([archive_path, str(tmp_path / "code"), "0" * 64, SUBMISSION]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "sha256 mismatch" in captured.err


@pytest.mark.parametrize(
    "submission",
    ["", "UPPER", "a" * 17, "with-dash", "with space", "x7k2q\n", "../x"],
)
def test_restore_rejects_invalid_submission(submission: str, tmp_path: Path) -> None:
    archive_path, sha256 = make_archive(tmp_path)

    with pytest.raises(_extract.ExtractError, match="invalid submission id"):
        _extract.restore(archive_path, str(tmp_path / "code"), sha256, submission)
    assert not (tmp_path / "code").exists()


def test_main_usage(capsys: pytest.CaptureFixture[str]) -> None:
    assert _extract.main(["only-one-argument"]) == 2
    assert "usage" in capsys.readouterr().err
