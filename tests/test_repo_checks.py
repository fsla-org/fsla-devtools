"""The standard checks `repo_checks` declares (`bazel/private/macro/checks.bzl`): the hook checks follow what the repository
passes, so the hermetic check never names a target the macro did not make."""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

CHECKS_BZL = Path(__file__).resolve().parents[1] / "bazel" / "private" / "macro" / "checks.bzl"
HOOKS = ["hook_pre_commit", "hook_pre_push", "hook_rules"]


def declared(**given):
    """The names `repo_checks` declares for the arguments `given`: its own `declared` expression, evaluated."""
    tree = ast.parse(CHECKS_BZL.read_text())
    constants = {}
    expression = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and [t.id for t in node.targets if isinstance(t, ast.Name)] == ["CHECKS"]:
            constants["CHECKS"] = ast.literal_eval(node.value)
        if isinstance(node, ast.FunctionDef) and node.name == "_repo_checks_impl":
            #: the attributes a call states nothing of: the macro's own defaults (an empty list, string or none)
            parameters = {"skip": [], "ruff": [], "with_aggregates": False, "hooks": "", "rules_hook": None}
            for statement in node.body:
                if isinstance(statement, ast.Assign) and statement.targets[0].id == "declared":
                    expression = statement.value
    assert expression is not None, "the repo_checks macro no longer assigns `declared`"
    scope = {**constants, **parameters, **given}
    return eval(compile(ast.Expression(expression), str(CHECKS_BZL), "eval"), scope)


class RepoChecks(unittest.TestCase):
    def test_no_hooks_declares_no_hook_check(self):
        names = declared()
        self.assertEqual([name for name in names if name.startswith("hook_")], [])
        self.assertIn("bazelversion", names)

    def test_each_hook_check_follows_its_argument(self):
        self.assertEqual([n for n in declared(hooks = "//:.githooks") if n.startswith("hook_")],
                         ["hook_pre_commit", "hook_pre_push"])
        self.assertEqual([n for n in declared(rules_hook = "//:r.py") if n.startswith("hook_")], ["hook_rules"])
        self.assertEqual([n for n in declared(hooks = "//:h", rules_hook = "//:r.py") if n.startswith("hook_")], HOOKS)


if __name__ == "__main__":
    unittest.main()
