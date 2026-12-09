"""THE ONE TEST a comparison's arm runs (`bazel/defs.bzl`'s `comparison`, a pair's arms): the arm its target hands it,
checked (`fsla_devtools.compare.pair.check`). A workspace's own is these lines; `tests/rules`' arms name this one."""
from __future__ import annotations

from fsla_devtools.compare.pair import Arm, check


def test_the_subject_is_the_reference():
    check(Arm.from_env())
