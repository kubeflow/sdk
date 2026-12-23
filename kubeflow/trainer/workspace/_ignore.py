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

"""Gitignore-style path matching for the workspace packager.

Only the standard library is used. The syntax follows ``gitignore(5)``: ``#`` comments,
``!`` negation, a trailing ``/`` for directory-only rules, a leading or inner ``/`` to anchor
the rule to the directory of the ignore file, and ``*``, ``?``, ``[...]`` and ``**`` globs.
Unlike ``fnmatch``, ``*`` never crosses a ``/``.
"""

from collections.abc import Iterable
from dataclasses import dataclass
import os
import re


@dataclass(frozen=True)
class _Rule:
    regex: re.Pattern[str]
    negate: bool
    dir_only: bool
    # Directory of the ignore file, relative to the workspace root ("" for the root).
    base: str


def _translate_bracket(pattern: str, start: int) -> tuple[str, int]:
    """Translate the ``[...]`` class that starts at ``start``; return (regex, next index)."""
    end = start + 1
    if end < len(pattern) and pattern[end] in "!^":
        end += 1
    if end < len(pattern) and pattern[end] == "]":
        end += 1
    while end < len(pattern) and pattern[end] != "]":
        end += 1
    if end >= len(pattern):
        # Unterminated class: git treats the bracket literally.
        return re.escape("["), start + 1
    body = pattern[start + 1 : end].replace("\\", "\\\\")
    if body[0] in "!^":
        body = "^" + body[1:]
    # A character class never matches the path separator.
    return f"(?!/)[{body}]", end + 1


def _translate(pattern: str) -> str:
    """Translate a gitignore glob into the body of a regular expression."""
    out = []
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if char == "*":
            j = i
            while j < len(pattern) and pattern[j] == "*":
                j += 1
            starts_segment = i == 0 or pattern[i - 1] == "/"
            ends_segment = j == len(pattern) or pattern[j] == "/"
            if j - i >= 2 and starts_segment and ends_segment:
                if j == len(pattern):
                    # "dir/**" matches everything below dir.
                    out.append(".*")
                    i = j
                else:
                    # "**/" matches zero or more directories.
                    out.append("(?:.*/)?")
                    i = j + 1
                continue
            out.append("[^/]*")
            i = j
            continue
        if char == "?":
            out.append("[^/]")
        elif char == "[":
            regex, i = _translate_bracket(pattern, i)
            out.append(regex)
            continue
        elif char == "\\" and i + 1 < len(pattern):
            out.append(re.escape(pattern[i + 1]))
            i += 2
            continue
        else:
            out.append(re.escape(char))
        i += 1
    return "".join(out)


def compile_rule(line: str, base: str = "") -> _Rule | None:
    """Compile one gitignore line. Returns None for blank lines and comments."""
    line = line.rstrip("\r\n")
    # Trailing spaces are ignored unless escaped with a backslash.
    while line.endswith(" ") and not line.endswith("\\ "):
        line = line[:-1]
    if not line or line.startswith("#"):
        return None

    negate = line.startswith("!")
    if negate or line.startswith(("\\!", "\\#")):
        line = line[1:]

    dir_only = line.endswith("/")
    line = line.rstrip("/")
    if not line:
        return None

    # A slash anywhere but at the end anchors the rule to the ignore file's directory.
    anchored = "/" in line
    line = line.lstrip("/")
    prefix = "^" if anchored else "^(?:.*/)?"
    return _Rule(
        regex=re.compile(prefix + _translate(line) + "$"),
        negate=negate,
        dir_only=dir_only,
        base=base,
    )


class RuleSet:
    """An ordered list of gitignore rules where the last matching rule wins."""

    def __init__(self, lines: Iterable[str] = (), base: str = ""):
        self._rules: list[_Rule] = []
        self.extend(lines, base)

    def __bool__(self) -> bool:
        return bool(self._rules)

    def extend(self, lines: Iterable[str], base: str = "") -> None:
        """Append the rules from ``lines``, relative to the ``base`` directory."""
        for line in lines:
            rule = compile_rule(line, base)
            if rule is not None:
                self._rules.append(rule)

    def extend_from_file(self, path: str | os.PathLike, base: str = "") -> None:
        """Append the rules of an ignore file if it exists."""
        if os.path.isfile(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                self.extend(f.read().splitlines(), base)

    def match(self, rel_path: str, is_dir: bool) -> bool | None:
        """Return True if ``rel_path`` is matched, False if it is re-included by a negated
        rule, and None if no rule applies."""
        verdict = None
        for rule in self._rules:
            if rule.dir_only and not is_dir:
                continue
            if rule.base:
                if not rel_path.startswith(rule.base + "/"):
                    continue
                candidate = rel_path[len(rule.base) + 1 :]
            else:
                candidate = rel_path
            if rule.regex.match(candidate):
                verdict = not rule.negate
        return verdict

    def match_path_or_parents(self, rel_path: str) -> bool:
        """Return True if the file ``rel_path`` or one of its parent directories matches.

        The deepest decision wins, so ``include=["src/", "!src/tests/"]`` keeps ``src/a.py``
        and drops ``src/tests/a_test.py``.
        """
        verdict = self.match(rel_path, is_dir=False)
        parent = rel_path
        while verdict is None and "/" in parent:
            parent = parent.rsplit("/", 1)[0]
            verdict = self.match(parent, is_dir=True)
        return bool(verdict)


class IgnoreSpec:
    """Decides which paths of a workspace are left out of the snapshot.

    Precedence, from lowest to highest: ``.gitignore`` files (deeper files win), the
    ``.kfignore`` file, then the ``exclude`` argument. A rule in a higher layer, including a
    negated ``!`` rule, overrides any lower layer. The built-in defaults (``.git/``,
    ``__pycache__/`` ...) are always excluded. Secret-file patterns are checked separately
    through ``is_secret``, because only an explicit ``include`` can override them.
    """

    def __init__(
        self,
        defaults: Iterable[str],
        secrets: Iterable[str],
        gitignore: RuleSet,
        kfignore: RuleSet,
        exclude: RuleSet,
    ):
        self._defaults = RuleSet(defaults)
        self._secrets = RuleSet(secrets)
        self.gitignore = gitignore
        self._layers = (gitignore, kfignore, exclude)

    def is_secret(self, rel_path: str, is_dir: bool) -> bool:
        """Return True if ``rel_path`` matches a well-known secret file pattern."""
        return bool(self._secrets.match(rel_path, is_dir))

    def is_ignored(self, rel_path: str, is_dir: bool) -> bool:
        """Return True if ``rel_path`` is excluded by the defaults or the ignore layers."""
        if self._defaults.match(rel_path, is_dir):
            return True
        verdict = None
        for layer in self._layers:
            layer_verdict = layer.match(rel_path, is_dir)
            if layer_verdict is not None:
                verdict = layer_verdict
        return bool(verdict)
