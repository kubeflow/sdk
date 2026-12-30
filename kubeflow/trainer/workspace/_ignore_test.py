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

"""Unit tests for the gitignore-style matcher of the workspace packager."""

import pytest

from kubeflow.test.common import TestCase
from kubeflow.trainer.workspace._ignore import RuleSet, compile_rule


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="basename glob", config={"rule": "*.py", "path": "a/b/c.py"}, expected_output=True
        ),
        TestCase(
            name="star stops at slash",
            config={"rule": "a/*.py", "path": "a/b/c.py"},
            expected_output=None,
        ),
        TestCase(
            name="leading double star",
            config={"rule": "**/c.py", "path": "c.py"},
            expected_output=True,
        ),
        TestCase(
            name="inner double star",
            config={"rule": "a/**/c.py", "path": "a/c.py"},
            expected_output=True,
        ),
        TestCase(
            name="trailing double star",
            config={"rule": "a/**", "path": "a/b/c.py"},
            expected_output=True,
        ),
        TestCase(
            name="trailing double star not dir",
            config={"rule": "a/**", "path": "a"},
            expected_output=None,
        ),
        TestCase(
            name="double star inside a name",
            config={"rule": "a**b", "path": "a/x/b"},
            expected_output=None,
        ),
        TestCase(
            name="bracket with closing bracket",
            config={"rule": "[]x].txt", "path": "].txt"},
            expected_output=True,
        ),
        TestCase(
            name="negated bracket",
            config={"rule": "[!a].txt", "path": "a.txt"},
            expected_output=None,
        ),
        TestCase(
            name="bracket never matches slash",
            config={"rule": "a[/]b", "path": "a/b"},
            expected_output=None,
        ),
        TestCase(
            name="unterminated bracket is literal",
            config={"rule": "[ab", "path": "[ab"},
            expected_output=True,
        ),
        TestCase(
            name="escaped star is literal",
            config={"rule": "\\*.txt", "path": "a.txt"},
            expected_output=None,
        ),
        TestCase(
            name="regex characters are literal",
            config={"rule": "a+(b).txt", "path": "a+(b).txt"},
            expected_output=True,
        ),
        TestCase(
            name="negation", config={"rule": "!keep.txt", "path": "keep.txt"}, expected_output=False
        ),
        TestCase(
            name="directory only rule on dir",
            config={"rule": "out/", "path": "x/out", "is_dir": True},
            expected_output=True,
        ),
        TestCase(
            name="directory only rule on file",
            config={"rule": "out/", "path": "x/out"},
            expected_output=None,
        ),
        TestCase(
            name="nested base applies below it",
            config={"rule": "*.tmp", "base": "sub", "path": "sub/a.tmp"},
            expected_output=True,
        ),
        TestCase(
            name="nested base ignores siblings",
            config={"rule": "*.tmp", "base": "sub", "path": "subdir/a.tmp"},
            expected_output=None,
        ),
        TestCase(
            name="anchored nested rule",
            config={"rule": "/a.tmp", "base": "sub", "path": "sub/x/a.tmp"},
            expected_output=None,
        ),
    ],
)
def test_rule_matching(test_case: TestCase) -> None:
    print("Executing test:", test_case.name)

    rules = RuleSet([test_case.config["rule"]], base=test_case.config.get("base", ""))
    verdict = rules.match(test_case.config["path"], is_dir=test_case.config.get("is_dir", False))

    assert verdict is test_case.expected_output

    print("test execution complete")


@pytest.mark.parametrize("line", ["", "   ", "# comment", "/", "!"])
def test_blank_and_comment_lines_are_skipped(line: str) -> None:
    assert compile_rule(line) is None


def test_last_matching_rule_wins() -> None:
    rules = RuleSet(["*.log", "!debug.log", "logs/debug.log"])
    assert rules.match("a.log", is_dir=False) is True
    assert rules.match("debug.log", is_dir=False) is False
    assert rules.match("logs/debug.log", is_dir=False) is True
