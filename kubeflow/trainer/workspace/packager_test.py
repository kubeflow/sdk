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

"""Unit tests for the workspace packager: selection, determinism and safe unpacking."""

import hashlib
import io
import logging
import os
from pathlib import Path
import tarfile

import pytest

from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.workspace import packager
from kubeflow.trainer.workspace.types import (
    UnsafePathError,
    WorkspaceError,
    WorkspaceTooLargeError,
)


def write_tree(root: Path, files: dict[str, str]) -> Path:
    """Create ``files`` (relative path -> content) under ``root``."""
    for rel_path, content in files.items():
        path = root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return root


def build_archive(members: list[tuple[tarfile.TarInfo, bytes | None]]) -> bytes:
    """Build a tar.gz archive from hand-crafted members."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for info, data in members:
            if data is not None:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            else:
                tar.addfile(info)
    return buffer.getvalue()


def member(name: str, member_type: bytes = tarfile.REGTYPE, linkname: str = "") -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type = member_type
    info.linkname = linkname
    return info


PROJECT = {
    "train.py": "from model import Net\n",
    "model.py": "class Net: ...\n",
    "configs/base.yaml": "lr: 0.1\n",
    "data/train.csv": "x,y\n",
    "src/pkg/__init__.py": "",
    "src/pkg/core.py": "VALUE = 1\n",
    "src/tests/core_test.py": "",
    "src/build/out.txt": "",
    "build/out.txt": "",
    "notes.tmp": "",
    "sub/notes.tmp": "",
    "sub/keep.ckpt": "",
    "model.ckpt": "",
    "a.txt": "",
    "c.txt": "",
    "ab.txt": "",
    "docs/x/y/guide.md": "",
    "logs/run.log": "",
    "nested/logs/run.log": "",
    ".git/config": "",
    "__pycache__/model.cpython-312.pyc": "",
    "src/pkg/__pycache__/core.cpython-312.pyc": "",
    "stale.pyc": "",
    ".ipynb_checkpoints/train-checkpoint.ipynb": "",
}


def selected(*extra_files: str) -> set[str]:
    """Files of PROJECT kept by the built-in excludes, plus ``extra_files``."""
    return set(PROJECT) - {
        ".git/config",
        "__pycache__/model.cpython-312.pyc",
        "src/pkg/__pycache__/core.cpython-312.pyc",
        "stale.pyc",
        ".ipynb_checkpoints/train-checkpoint.ipynb",
    } | set(extra_files)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="built-in excludes only",
            expected_output=selected(),
        ),
        TestCase(
            name="root .gitignore with directory rule, glob and negation",
            config={"files": {".gitignore": "# comment\n\ndata/\n*.ckpt\n!sub/keep.ckpt\n"}},
            expected_output=selected(".gitignore") - {"data/train.csv", "model.ckpt"},
        ),
        TestCase(
            name="anchored rule only matches at the root",
            config={"exclude": ["/build"]},
            expected_output=selected() - {"build/out.txt"},
        ),
        TestCase(
            name="unanchored rule matches at any depth",
            config={"exclude": ["build/"]},
            expected_output=selected() - {"build/out.txt", "src/build/out.txt"},
        ),
        TestCase(
            name="double-star patterns",
            config={"exclude": ["**/logs", "docs/**/*.md"]},
            expected_output=selected()
            - {"logs/run.log", "nested/logs/run.log", "docs/x/y/guide.md"},
        ),
        TestCase(
            name="single-character and bracket globs do not cross directories",
            config={"exclude": ["?.txt", "[!c]b.txt"]},
            expected_output=selected() - {"a.txt", "c.txt", "ab.txt"},
        ),
        TestCase(
            name="nested .gitignore only applies below its directory",
            config={"files": {"sub/.gitignore": "*.tmp\n"}},
            expected_output=selected("sub/.gitignore") - {"sub/notes.tmp"},
        ),
        TestCase(
            name=".kfignore overrides .gitignore",
            config={"files": {".gitignore": "data/\n", ".kfignore": "!data/\nconfigs/\n"}},
            expected_output=selected(".gitignore", ".kfignore") - {"configs/base.yaml"},
        ),
        TestCase(
            name="exclude overrides a .kfignore negation",
            config={"files": {".kfignore": "!*.tmp\n"}, "exclude": ["*.tmp"]},
            expected_output=selected(".kfignore") - {"notes.tmp", "sub/notes.tmp"},
        ),
        TestCase(
            name="built-in excludes cannot be re-included",
            config={"exclude": ["!__pycache__/", "!*.pyc"]},
            expected_output=selected(),
        ),
        TestCase(
            name="include keeps matching files only",
            config={"include": ["*.py"]},
            expected_output={
                "train.py",
                "model.py",
                "src/pkg/__init__.py",
                "src/pkg/core.py",
                "src/tests/core_test.py",
            },
        ),
        TestCase(
            name="include a directory minus a negated sub-directory",
            config={"include": ["src/", "!src/tests/"]},
            expected_output={"src/pkg/__init__.py", "src/pkg/core.py", "src/build/out.txt"},
        ),
        TestCase(
            name="include and exclude combined",
            config={"include": ["src/"], "exclude": ["build/"]},
            expected_output={"src/pkg/__init__.py", "src/pkg/core.py", "src/tests/core_test.py"},
        ),
        TestCase(
            name="directory-only rule does not match a file",
            config={"files": {"out": "file named like a directory\n"}, "exclude": ["out/"]},
            expected_output=selected("out"),
        ),
        TestCase(
            name="escaped leading hash and trailing spaces",
            config={"files": {"#notes.md": ""}, "exclude": ["\\#notes.md", "a.txt   "]},
            expected_output=selected() - {"a.txt"},
        ),
    ],
)
def test_pack_file_selection(test_case: TestCase, tmp_path: Path) -> None:
    """pack() applies built-in excludes, ignore files, include and exclude like git."""
    print("Executing test:", test_case.name)

    write_tree(tmp_path, {**PROJECT, **test_case.config.get("files", {})})
    snapshot = packager.pack(
        tmp_path,
        include=test_case.config.get("include"),
        exclude=test_case.config.get("exclude"),
    )

    assert set(snapshot.files) == test_case.expected_output
    assert snapshot.files == sorted(snapshot.files)
    with tarfile.open(fileobj=io.BytesIO(snapshot.archive), mode="r:gz") as tar:
        assert tar.getnames() == snapshot.files

    print("test execution complete")


def test_pack_is_deterministic(tmp_path: Path) -> None:
    """The sha256 only depends on paths, contents, executable bits and symlink targets."""
    files = {"train.py": "print(1)\n", "pkg/a.py": "A = 1\n", "pkg/b/c.yaml": "c: 1\n"}
    first = write_tree(tmp_path / "first", files)
    # Same tree, created in reverse order in another directory.
    second = write_tree(tmp_path / "second", dict(reversed(files.items())))
    for root in (first, second):
        os.symlink("pkg/a.py", root / "link.py")
        (root / "run.sh").write_text("#!/bin/sh\n")

    (first / "run.sh").chmod(0o700)
    (second / "run.sh").chmod(0o755)
    (second / "train.py").chmod(0o600)
    os.utime(second / "pkg" / "a.py", (1, 1))

    baseline = packager.pack(first)
    assert packager.pack(first).archive == baseline.archive
    assert packager.pack(second).sha256 == baseline.sha256
    assert baseline.sha256 == hashlib.sha256(baseline.archive).hexdigest()
    assert baseline.size_bytes == len(baseline.archive)

    (second / "run.sh").chmod(0o644)
    assert packager.pack(second).sha256 != baseline.sha256, "executable bit is content"
    (second / "run.sh").chmod(0o755)
    (second / "pkg" / "a.py").write_text("A = 2\n")
    assert packager.pack(second).sha256 != baseline.sha256


def test_pack_normalizes_metadata(tmp_path: Path) -> None:
    """Archive members and the gzip header carry no time, owner or host information."""
    write_tree(tmp_path, {"train.py": "", "bin/run.sh": ""})
    (tmp_path / "bin" / "run.sh").chmod(0o750)
    (tmp_path / "train.py").chmod(0o600)

    archive = packager.pack(tmp_path).archive

    # Gzip header: FLG (byte 3) without FNAME, MTIME (bytes 4-8) zeroed.
    assert archive[3] == 0
    assert archive[4:8] == b"\x00\x00\x00\x00"
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        modes = {}
        for info in tar.getmembers():
            assert (info.mtime, info.uid, info.gid, info.uname, info.gname) == (0, 0, 0, "", "")
            modes[info.name] = info.mode
    assert modes == {"bin/run.sh": 0o755, "train.py": 0o644}


def test_pack_dereferences_symlinks(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Symlinks inside the workspace are stored as the files they point to."""
    write_tree(tmp_path, {"configs/prod.yaml": "lr: 1\n", "train.py": ""})
    os.symlink("configs/prod.yaml", tmp_path / "config.yaml")
    os.symlink(tmp_path / "configs" / "prod.yaml", tmp_path / "configs" / "absolute.yaml")
    os.symlink("configs", tmp_path / "configs_link")
    os.symlink("missing.txt", tmp_path / "dangling.txt")

    with caplog.at_level(logging.WARNING):
        snapshot = packager.pack(tmp_path)

    assert snapshot.files == [
        "config.yaml",
        "configs/absolute.yaml",
        "configs/prod.yaml",
        "configs_link/absolute.yaml",
        "configs_link/prod.yaml",
        "train.py",
    ]
    with tarfile.open(fileobj=io.BytesIO(snapshot.archive), mode="r:gz") as tar:
        assert all(m.isreg() for m in tar.getmembers())
        config = tar.extractfile("config.yaml")
        assert config is not None and config.read() == b"lr: 1\n"
    assert "dangling.txt" in caplog.text


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(name="link to the workspace root", config={"link": "loop", "target": "."}),
        TestCase(name="link to a parent directory", config={"link": "a/b/up", "target": ".."}),
    ],
)
def test_pack_rejects_symlink_cycles(test_case: TestCase, tmp_path: Path) -> None:
    print("Executing test:", test_case.name)

    write_tree(tmp_path, {"a/b/train.py": ""})
    os.symlink(test_case.config["target"], tmp_path / test_case.config["link"])

    with pytest.raises(UnsafePathError, match="cycle"):
        packager.pack(tmp_path)

    print("test execution complete")


def test_pack_directory_rule_excludes_symlink_to_directory(tmp_path: Path) -> None:
    """A "data/" rule also leaves out a "data" symlink to a directory outside the workspace."""
    outside = write_tree(tmp_path / "datasets", {"big.bin": ""})
    root = write_tree(tmp_path / "project", {"train.py": ""})
    os.symlink(outside, root / "data")

    with pytest.raises(UnsafePathError, match="data"):
        packager.pack(root)
    assert packager.pack(root, exclude=["data/"]).files == ["train.py"]


def test_pack_skips_special_files(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    write_tree(tmp_path, {"train.py": ""})
    os.mkfifo(tmp_path / "pipe")

    with caplog.at_level(logging.DEBUG):
        snapshot = packager.pack(tmp_path)

    assert snapshot.files == ["train.py"]
    assert "Skipping pipe" in caplog.text


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="path is a file",
            expected_status=FAILED,
            config={"path": "train.py"},
            expected_error=WorkspaceError,
        ),
        TestCase(
            name="path does not exist",
            expected_status=FAILED,
            config={"path": "missing"},
            expected_error=WorkspaceError,
        ),
        TestCase(
            name="nothing selected",
            expected_status=FAILED,
            config={"include": ["*.ipynb"]},
            expected_error=WorkspaceError,
        ),
        TestCase(
            name="exclude given as a string",
            expected_status=FAILED,
            config={"exclude": "data/"},
            expected_error=ValueError,
        ),
        TestCase(
            name="include with a non-string pattern",
            expected_status=FAILED,
            config={"include": ["*.py", 1]},
            expected_error=ValueError,
        ),
        TestCase(
            name="non-positive size limit",
            expected_status=FAILED,
            config={"max_size_bytes": 0},
            expected_error=ValueError,
        ),
        TestCase(
            name="symlink escaping the workspace",
            expected_status=FAILED,
            config={"symlink": ("leak", "/etc")},
            expected_error=UnsafePathError,
        ),
        TestCase(
            name="relative symlink escaping the workspace",
            expected_status=FAILED,
            config={"symlink": ("leak", "../..")},
            expected_error=UnsafePathError,
        ),
        TestCase(
            name="escaping symlink that is excluded",
            expected_status=SUCCESS,
            config={"symlink": ("leak", "/etc"), "exclude": ["leak"]},
            expected_output=["train.py"],
        ),
    ],
)
def test_pack_errors(test_case: TestCase, tmp_path: Path) -> None:
    print("Executing test:", test_case.name)

    write_tree(tmp_path, {"train.py": ""})
    if "symlink" in test_case.config:
        name, target = test_case.config["symlink"]
        os.symlink(target, tmp_path / name)
    kwargs = {
        key: test_case.config[key]
        for key in ("include", "exclude", "max_size_bytes")
        if key in test_case.config
    }
    path = tmp_path / test_case.config.get("path", "")

    if test_case.expected_status == FAILED:
        assert test_case.expected_error is not None
        with pytest.raises(test_case.expected_error):
            packager.pack(path, **kwargs)
    else:
        assert packager.pack(path, **kwargs).files == test_case.expected_output

    print("test execution complete")


def test_pack_too_large_names_five_largest_files(tmp_path: Path) -> None:
    """The size error names the five biggest files so users know what to exclude."""
    write_tree(tmp_path, {"train.py": "print(1)\n"})
    (tmp_path / "data").mkdir()
    for index, size_kib in enumerate([64, 8, 32, 4, 16, 2]):
        (tmp_path / "data" / f"f{index}.bin").write_bytes(os.urandom(size_kib * 1024))

    with pytest.raises(WorkspaceTooLargeError) as error:
        packager.pack(tmp_path, max_size_bytes=16 * 1024)

    message = str(error.value)
    assert "16.0 KiB" in message
    assert (
        "Largest files: data/f0.bin (64.0 KiB), data/f2.bin (32.0 KiB), data/f4.bin (16.0 KiB), "
        "data/f1.bin (8.0 KiB), data/f3.bin (4.0 KiB)."
    ) in message
    assert "f5.bin" not in message
    assert packager.pack(tmp_path, exclude=["data/"], max_size_bytes=16 * 1024)


SECRETS = {
    ".env": "TOKEN=1\n",
    ".env.prod": "",
    "certs/server.pem": "",
    "certs/server.key": "",
    "id_rsa": "",
    "id_rsa.pub": "",
    ".netrc": "",
    ".aws/credentials": "",
    ".ssh/config": "",
    ".kube/config": "",
}


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(name="secrets are excluded by default", expected_output=["train.py"]),
        TestCase(
            name="a wildcard include does not ship secrets",
            config={"include": ["*"]},
            expected_output=["train.py"],
        ),
        TestCase(
            name="explicitly named secret files and directories are shipped",
            config={"include": ["train.py", ".env", "/.aws/", "certs/server.pem"]},
            expected_output=[".aws/credentials", ".env", "certs/server.pem", "train.py"],
        ),
        TestCase(
            name="an explicit include does not override exclude",
            config={"include": ["train.py", ".env"], "exclude": [".env"]},
            expected_output=["train.py"],
        ),
    ],
)
def test_pack_secret_files(
    test_case: TestCase, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    print("Executing test:", test_case.name)

    write_tree(tmp_path, {"train.py": "", **SECRETS})

    with caplog.at_level(logging.WARNING):
        snapshot = packager.pack(tmp_path, **test_case.config)

    assert snapshot.files == test_case.expected_output
    shipped_secrets = [f for f in snapshot.files if f != "train.py"]
    for secret in shipped_secrets:
        assert secret.split("/")[0] in caplog.text
    if not shipped_secrets:
        assert "secret" not in caplog.text

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="link to a secret file is skipped like its target",
            config={"files": {".env": "TOKEN=1"}, "links": {"config.txt": ".env"}},
            expected_output=["train.py"],
        ),
        TestCase(
            name="link to a secret file in a parent directory is skipped",
            config={"files": {".env": "TOKEN=1"}, "links": {"configs/prod.yaml": "../.env"}},
            expected_output=["train.py"],
        ),
        TestCase(
            name="link is shipped when include names the secret target",
            config={
                "files": {".env": "TOKEN=1"},
                "links": {"config.txt": ".env"},
                "include": ["config.txt", ".env", "train.py"],
            },
            expected_output=[".env", "config.txt", "train.py"],
        ),
        TestCase(
            name="including only the link does not name the secret target",
            config={
                "files": {".env": "TOKEN=1"},
                "links": {"config.txt": ".env"},
                "include": ["config.txt", "train.py"],
            },
            expected_output=["train.py"],
        ),
        TestCase(
            name="include patterns select links by their own path",
            config={
                "files": {"configs/a.yaml": ""},
                "links": {"a.yaml": "configs/a.yaml"},
                "include": ["/a.yaml"],
            },
            expected_output=["a.yaml"],
        ),
        TestCase(
            name="link into a secret directory is skipped",
            config={"files": {".ssh/id_ed25519": "KEY"}, "links": {"key.txt": ".ssh/id_ed25519"}},
            expected_output=["train.py"],
        ),
        TestCase(
            name="link to a secret directory is skipped",
            config={"files": {".aws/credentials": "KEY"}, "links": {"aws": ".aws"}},
            expected_output=["train.py"],
        ),
        TestCase(
            name="link to a file of an excluded directory is skipped",
            config={
                "files": {"private/notes.txt": ""},
                "links": {"notes.txt": "private/notes.txt"},
                "exclude": ["private/"],
            },
            expected_output=["train.py"],
        ),
        TestCase(
            name="link to a .gitignore'd file is skipped",
            config={
                "files": {".gitignore": "*.log\n", "run.log": ""},
                "links": {"run.txt": "run.log"},
            },
            expected_output=[".gitignore", "train.py"],
        ),
        TestCase(
            name="link to a file ignored by a nested .gitignore that is not walked yet",
            config={
                "files": {"sub/.gitignore": "secret.yaml\n", "sub/secret.yaml": ""},
                "links": {"s.yaml": "sub/secret.yaml"},
            },
            expected_output=["sub/.gitignore", "train.py"],
        ),
        TestCase(
            name="link to a file of a built-in excluded directory is skipped",
            config={"files": {".git/config": ""}, "links": {"git.cfg": ".git/config"}},
            expected_output=["train.py"],
        ),
        TestCase(
            name="files reached through a directory link follow the rules of their real path",
            config={
                "files": {
                    ".kfignore": "conf/private.yaml\n",
                    "conf/a.yaml": "",
                    "conf/private.yaml": "",
                    "conf/.gitignore": "*.tmp\n",
                    "conf/x.tmp": "",
                },
                "links": {"cfg": "conf"},
            },
            expected_output=[
                ".kfignore",
                "cfg/.gitignore",
                "cfg/a.yaml",
                "conf/.gitignore",
                "conf/a.yaml",
                "train.py",
            ],
        ),
    ],
)
def test_pack_applies_selection_rules_to_symlink_targets(
    test_case: TestCase, tmp_path: Path
) -> None:
    """A link cannot smuggle an excluded or secret file in under another name."""
    print("Executing test:", test_case.name)

    write_tree(tmp_path, {"train.py": "", **test_case.config["files"]})
    for link, target in test_case.config["links"].items():
        (tmp_path / link).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, tmp_path / link)

    snapshot = packager.pack(
        tmp_path,
        include=test_case.config.get("include"),
        exclude=test_case.config.get("exclude"),
    )

    assert snapshot.files == test_case.expected_output
    if "include" not in test_case.config:
        with tarfile.open(fileobj=io.BytesIO(snapshot.archive), mode="r:gz") as tar:
            for info in tar.getmembers():
                data = tar.extractfile(info)
                assert data is not None
                content = data.read()
                assert b"KEY" not in content and b"TOKEN" not in content

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="as many files as the restore accepts",
            config={"files": 3, "max_members": 3},
        ),
        TestCase(
            name="one file more than the restore accepts",
            expected_status=FAILED,
            config={"files": 4, "max_members": 3},
            expected_output="4 files, more than the limit of 3",
        ),
        TestCase(
            name="compressible file exactly at the 1 MiB expansion floor",
            config={"zeros": 1024 * 1024},
        ),
        TestCase(
            name="compressible file one byte over the expansion limit",
            expected_status=FAILED,
            config={"zeros": 1024 * 1024 + 1},
            expected_output="more than 64 times its compressed size",
        ),
    ],
)
def test_pack_enforces_restore_limits(
    test_case: TestCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pack() refuses exactly what the restore would refuse: whatever packs also restores."""
    print("Executing test:", test_case.name)

    if "max_members" in test_case.config:
        monkeypatch.setattr(packager._extract, "MAX_MEMBERS", test_case.config["max_members"])
    root = tmp_path / "project"
    root.mkdir()
    write_tree(root, {f"f{i}.py": "" for i in range(test_case.config.get("files", 0))})
    if "zeros" in test_case.config:
        (root / "zeros.bin").write_bytes(bytes(test_case.config["zeros"]))

    if test_case.expected_status == FAILED:
        with pytest.raises(WorkspaceTooLargeError, match=test_case.expected_output):
            packager.pack(root)
    else:
        snapshot = packager.pack(root)
        packager.unpack(snapshot.archive, tmp_path / "dest", snapshot.sha256)
        assert sorted(p.name for p in (tmp_path / "dest").iterdir()) == snapshot.files

    print("test execution complete")


def test_unpack_rejects_decompression_bombs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bomb = build_archive([(member("zeros.bin"), bytes(8 * 1024 * 1024))])
    with pytest.raises(WorkspaceError, match="expands to more than"):
        packager.unpack(bomb, tmp_path / "dest", hashlib.sha256(bomb).hexdigest())

    many = build_archive([(member(f"f{i}.txt"), b"") for i in range(5)])
    monkeypatch.setattr(packager._extract, "MAX_MEMBERS", 4)
    with pytest.raises(WorkspaceError, match="more than 4 members"):
        packager.unpack(many, tmp_path / "dest", hashlib.sha256(many).hexdigest())
    assert not (tmp_path / "dest").exists()


def test_unpack_round_trip(tmp_path: Path) -> None:
    root = write_tree(tmp_path / "src", {"train.py": "print(1)\n", "pkg/a.py": "A = 1\n"})
    (root / "run.sh").write_text("#!/bin/sh\n")
    (root / "run.sh").chmod(0o755)
    os.symlink("pkg/a.py", root / "link.py")
    snapshot = packager.pack(root)
    dest = tmp_path / "dest"

    packager.unpack(snapshot.archive, dest, snapshot.sha256)

    assert (dest / "train.py").read_text() == "print(1)\n"
    assert (dest / "pkg" / "a.py").read_text() == "A = 1\n"
    assert os.access(dest / "run.sh", os.X_OK)
    assert not os.access(dest / "train.py", os.X_OK)
    assert not (dest / "link.py").is_symlink()
    assert (dest / "link.py").read_text() == "A = 1\n"
    # Packing the restored tree gives back the very same snapshot.
    assert packager.pack(dest).sha256 == snapshot.sha256


def test_unpack_rejects_tampered_archive(tmp_path: Path) -> None:
    root = write_tree(tmp_path / "src", {"train.py": "print(1)\n"})
    snapshot = packager.pack(root)
    tampered = build_archive([(member("train.py"), b"import os; os.system('id')\n")])
    dest = tmp_path / "dest"

    with pytest.raises(WorkspaceError, match="sha256 mismatch"):
        packager.unpack(tampered, dest, snapshot.sha256)
    assert not dest.exists()

    garbage = b"not a tar.gz archive"
    with pytest.raises(WorkspaceError, match="Failed to unpack"):
        packager.unpack(garbage, dest, hashlib.sha256(garbage).hexdigest())


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(name="absolute path", config={"members": [(member("/tmp/evil"), b"x")]}),
        TestCase(name="parent traversal", config={"members": [(member("../evil"), b"x")]}),
        TestCase(name="inner traversal", config={"members": [(member("a/../../evil"), b"x")]}),
        TestCase(name="dot component", config={"members": [(member("./a/./b"), b"x")]}),
        TestCase(
            name="absolute symlink",
            config={"members": [(member("etc", tarfile.SYMTYPE, "/etc"), None)]},
        ),
        TestCase(
            name="symlink inside the archive",
            config={"members": [(member("a/link", tarfile.SYMTYPE, "../ok.txt"), None)]},
        ),
        TestCase(
            name="write through an archive symlink",
            config={
                "members": [
                    (member("dir", tarfile.SYMTYPE, "sub"), None),
                    (member("dir/evil"), b"x"),
                ]
            },
        ),
        TestCase(
            name="hard link",
            config={"members": [(member("passwd", tarfile.LNKTYPE, "/etc/passwd"), None)]},
        ),
        TestCase(
            name="character device",
            config={"members": [(member("null", tarfile.CHRTYPE), None)]},
        ),
        TestCase(name="fifo", config={"members": [(member("pipe", tarfile.FIFOTYPE), None)]}),
    ],
)
def test_unpack_rejects_unsafe_members(test_case: TestCase, tmp_path: Path) -> None:
    """Malicious members are rejected before anything is written."""
    print("Executing test:", test_case.name)

    archive = build_archive([(member("ok.txt"), b"ok"), *test_case.config["members"]])
    dest = tmp_path / "dest"

    with pytest.raises(UnsafePathError):
        packager.unpack(archive, dest, hashlib.sha256(archive).hexdigest())

    # Nothing was written, neither in dest nor next to it.
    assert list(tmp_path.iterdir()) == []

    print("test execution complete")


def test_unpack_does_not_follow_existing_symlinks(tmp_path: Path) -> None:
    """A symlink already present in the destination cannot redirect writes outside of it."""
    outside = tmp_path / "outside"
    outside.mkdir()
    dest = tmp_path / "dest"
    dest.mkdir()
    os.symlink(outside, dest / "pkg")
    archive = build_archive([(member("pkg/evil.py"), b"x")])

    with pytest.raises(UnsafePathError):
        packager.unpack(archive, dest, hashlib.sha256(archive).hexdigest())
    assert list(outside.iterdir()) == []


def test_unpack_replaces_existing_symlink_file(tmp_path: Path) -> None:
    """Extracting a file over an existing symlink replaces the link, not its target."""
    target = tmp_path / "target.txt"
    target.write_text("keep")
    dest = tmp_path / "dest"
    dest.mkdir()
    os.symlink(target, dest / "train.py")
    archive = build_archive([(member("train.py"), b"new")])

    packager.unpack(archive, dest, hashlib.sha256(archive).hexdigest())

    assert not (dest / "train.py").is_symlink()
    assert (dest / "train.py").read_text() == "new"
    assert target.read_text() == "keep"
