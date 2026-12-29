"""Rule validation and lookup against tracked documents."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from fsla_devtools.rules import FormError, glob_match, load, parse
from fsla_devtools.rules.__main__ import statements
from fsla_devtools.rules.check import check

ROOT = Path(__file__).resolve().parents[1]

RULE = """---
id: kernels/uniform-switch
rule: Every CTA-uniform branch on structure is a uniform switch.
applies-to:
  - "src/**/*.cuh"
enforced-by: //tools:drift_guards
---
## Good
uniform_switch(arm, ...)
## Bad
if (arm == 2) { ... }
"""
SPEC = """---
id: carry/launch
spec: The carry launches one CTA an SM.
applies-to: src/carry/*.cuh
---
## What
One CTA an SM.
## Why
The owner's ruling: latency hiding is the kernel's job.
"""


def repo(files: dict[str, str]) -> Path:
    """A git repository in a fresh folder holding `files`, all tracked."""
    root = Path(tempfile.mkdtemp())
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    return root


TREE = {"src/carry/carry.cuh": "", "src/intra/intra.cuh": "", "README.md": "", "docs/guides/switch.md": ""}


class Form(unittest.TestCase):
    def test_a_rule_and_a_spec_parse(self):
        rule = parse(RULE, "docs/rules/kernels/uniform-switch.md")
        self.assertEqual((rule.kind, rule.id, rule.applies_to), ("rule", "kernels/uniform-switch", ("src/**/*.cuh",)))
        spec = parse(SPEC, "docs/specs/carry/launch.md")
        self.assertEqual((spec.kind, spec.applies_to, spec.enforced_by), ("spec", ("src/carry/*.cuh",), ""))

    def test_globs(self):
        self.assertTrue(glob_match("src/**/*.cuh", "src/carry/a.cuh"))
        self.assertTrue(glob_match("src/**/*.cuh", "src/a.cuh"))
        self.assertTrue(glob_match("**", "a/b/c"))
        self.assertTrue(glob_match("docs/**", "docs/a/b.md"))
        self.assertFalse(glob_match("src/*.cuh", "src/carry/a.cuh"))
        self.assertFalse(glob_match("README.md", "docs/README.md"))
        self.assertTrue(glob_match("**/*.md", "docs/README.md"))
        self.assertTrue(glob_match("src/?.h", "src/a.h"))


class Check(unittest.TestCase):
    def refusals(self, files: dict[str, str]) -> list[str]:
        return check(repo({**TREE, **files}))[1]

    def test_a_clean_tree_passes_with_the_shared_rules(self):
        docs, refusals = check(repo({**TREE, "docs/rules/kernels/uniform-switch.md": RULE,
                                     "docs/specs/carry/launch.md": SPEC}))
        self.assertEqual(refusals, [])
        self.assertEqual(sorted(d.id for d in docs if not d.shared), ["carry/launch", "kernels/uniform-switch"])
        self.assertTrue(any(d.shared for d in docs))

    def assert_refused(self, files: dict[str, str], *words: str):
        found = self.refusals(files)
        self.assertEqual(len(found), 1, found)
        for word in words:
            self.assertIn(word, found[0])

    def test_no_front_matter(self):
        self.assert_refused({"docs/rules/a.md": "# A rule\n"}, "docs/rules/a.md:1", "no front matter")

    def test_an_unclosed_front_matter(self):
        self.assert_refused({"docs/rules/a.md": "---\nid: a\n"}, "never closed")

    def test_an_unknown_key(self):
        self.assert_refused({"docs/rules/a.md": RULE.replace("enforced-by:", "owner: me\nenforced-by:")},
                            "`owner` is no key")

    def test_a_rule_naming_no_enforcement(self):
        self.assert_refused({"docs/rules/a.md": RULE.replace("enforced-by: //tools:drift_guards\n", "")},
                            "names `enforced-by`")

    def test_a_review_with_no_reason(self):
        self.assert_refused({"docs/rules/a.md": RULE.replace("//tools:drift_guards", "review:")}, "why the rule")

    def test_a_rule_with_no_bad_example(self):
        self.assert_refused({"docs/rules/a.md": RULE.replace("## Bad", "## Also")}, "missing Bad")

    def test_a_spec_with_no_why(self):
        self.assert_refused({"docs/specs/a.md": SPEC.replace("## Why", "## Because")}, "missing Why")

    def test_both_kinds_or_neither(self):
        self.assert_refused({"docs/rules/a.md": RULE.replace("rule: ", "spec: x\nrule: ")}, "exactly one")

    def test_an_order_is_an_integer(self):
        self.assertEqual(parse(SPEC.replace("applies-to:", "order: 3\napplies-to:"), "x.md").order, 3)
        self.assertIsNone(parse(SPEC, "x.md").order)
        self.assertEqual(parse(RULE.replace("applies-to:", "order: -1\napplies-to:"), "x.md").order, -1)
        for bad in ("first", "1.5", ""):
            with self.assertRaisesRegex(FormError, "order"):
                parse(SPEC.replace("applies-to:", f"order: {bad}\napplies-to:"), "x.md")
        unordered = SPEC.replace("applies-to:", "order: one\napplies-to:")
        self.assertIn("is not an integer", "\n".join(self.refusals({"docs/specs/carry/launch.md": unordered})))

    def test_a_bad_id(self):
        self.assert_refused({"docs/rules/a.md": RULE.replace("id: kernels/uniform-switch", "id: Uniform Switch")},
                            "lowercase words")

    def test_a_spec_under_rules(self):
        self.assert_refused({"docs/rules/a.md": SPEC}, "a spec sits under docs/specs/")

    def test_a_stale_path(self):
        self.assert_refused({"docs/rules/a.md": RULE.replace("src/**/*.cuh", "csrc/old/**")},
                            "`csrc/old/**` matches no tracked file")

    def test_one_stale_glob_among_live_ones(self):
        stale = RULE.replace('  - "src/**/*.cuh"\n', '  - "src/**/*.cuh"\n  - "gone.py"\n')
        self.assert_refused({"docs/rules/a.md": stale}, "`gone.py`")

    def test_a_duplicate_id(self):
        self.assert_refused({"docs/rules/a.md": RULE, "docs/rules/b.md": RULE}, "id `kernels/uniform-switch`")

    def test_an_id_a_shared_rule_holds(self):
        self.assert_refused({"docs/rules/a.md": RULE.replace("kernels/uniform-switch", "documentation/current-state")},
                            "is also shared/documentation/current-state.md's")

    def test_a_guide_the_tree_does_not_hold(self):
        self.assertEqual(self.refusals({"docs/rules/a.md": RULE.replace("---\n##", "guide: docs/guides/switch.md\n---\n##")}),
                         [])
        self.assert_refused({"docs/rules/a.md": RULE.replace("---\n##", "guide: docs/guides/gone.md\n---\n##")},
                            "guide `docs/guides/gone.md`")

    def test_an_untracked_rule_is_not_the_gates(self):
        root = repo({**TREE, "docs/rules/a.md": RULE})
        (root / "docs/rules/b.md").write_text("not a rule")
        self.assertEqual(check(root)[1], [])

    def test_the_shared_rules_parse(self):
        self.assertEqual(check(repo(TREE))[1], [])


class ForBriefs(unittest.TestCase):
    def test_one_line_a_doc_for_files_and_folders(self):
        root = repo({**TREE, "docs/rules/kernels/uniform-switch.md": RULE, "docs/specs/carry/launch.md": SPEC})
        lines = statements(root, [str(root / "src/carry")])
        self.assertIn("rule kernels/uniform-switch: Every CTA-uniform branch on structure is a uniform switch.", lines)
        self.assertIn("spec carry/launch: The carry launches one CTA an SM.", lines)
        self.assertLess(lines.index("rule documentation/fresh-with-every-change: A change that makes a doc's statement "
                                    "untrue updates that doc in the same change."),
                        lines.index("spec carry/launch: The carry launches one CTA an SM."))
        self.assertEqual([x for x in statements(root, [str(root / "src/intra/intra.cuh")]) if "carry/" in x], [])


class ThisRepository(unittest.TestCase):
    def test_the_shared_rules_are_in_form(self):
        for path in sorted((ROOT / "fsla_devtools" / "rules" / "shared").rglob("*.md")):
            try:
                parse(path.read_text(), str(path), shared=True)
            except FormError as ex:
                self.fail(str(ex))

    def test_the_gpu_reference_applies_to_hopper_paths_alone(self):

        docs, _ = load(ROOT)
        reference = [d for d in docs if d.shared and d.id.startswith("gpu/")]
        self.assertEqual(len(reference), 45)
        for path in ("csrc/fsla/src/carry/hopper/carry.cuh", "csrc/fsla/src/hopper/a.cu", "docs/specs/kernels/carry/hopper.md",
                     "probes/sm90a.cu", "probes/common/wgmma.cuh"):
            self.assertEqual(sum(d.applies(path) for d in reference), 45, path)
        for path in ("csrc/fsla/src/carry/blackwell/carry.cuh", "csrc/fsla/src/carry/carry.cuh",
                     "docs/specs/kernels/carry/blackwell.md", "docs/specs/kernels/carry/carry.md", "probes/sm100a.cu",
                     "probes/sm80.cu", "probes/common/tcgen05.cuh", "probes/common/core.cuh"):
            self.assertEqual(sum(d.applies(path) for d in reference), 0, path)
