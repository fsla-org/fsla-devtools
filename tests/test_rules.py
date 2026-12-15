"""The rules and specs (`fsla_devtools.rules`): the gate's check refusing each planted bad file, the edit hook showing a
doc once a session and agent and again after a compaction, its parts ending in slice order when the real dispatcher runs
them together, the brief's one-liners, and this repository passing."""
from __future__ import annotations

import io
import json
import os
import re
import selectors
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from fsla_devtools.rules import FormError, glob_match, load, parse
from fsla_devtools.rules.__main__ import statements
from fsla_devtools.rules.check import check
from fsla_devtools.rules.hook import ORDER_WAIT, ranked, specificity
from fsla_devtools.rules.hook import main as hook_main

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


PARTS = 8


def run_parts(root: Path, call: dict, parts: int = PARTS) -> list[str]:
    """What the hook prints for a call, part by part, as the dispatcher runs it (one process each; here in turn): each
    part's added context, the empty ones left out, in order."""
    found = []
    for part in range(parts):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"FSLA_HOOK_PART": str(part), "FSLA_HOOK_PARTS": str(parts)}), redirect_stdout(out):
            assert hook_main(root, io.StringIO(json.dumps(call))) == 0
        if out.getvalue():
            found.append(json.loads(out.getvalue())["hookSpecificOutput"]["additionalContext"])
    return found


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

    def test_a_subagent_value_is_full_or_absent(self):
        self.assertEqual(parse(SPEC.replace("applies-to:", "subagent: full\napplies-to:"), "x.md").subagent, "full")
        self.assertEqual(parse(RULE.replace("applies-to:", "subagent: full\napplies-to:"), "x.md").subagent, "full")
        self.assertEqual(parse(SPEC, "x.md").subagent, "")
        for bad in ("whole", "yes", ""):
            with self.assertRaisesRegex(FormError, "subagent"):
                parse(SPEC.replace("applies-to:", f"subagent: {bad}\napplies-to:"), "x.md")
        flagged = SPEC.replace("applies-to:", "subagent: one-line\napplies-to:")
        self.assertIn("is not `full`", "\n".join(self.refusals({"docs/specs/carry/launch.md": flagged})))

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


class Hook(unittest.TestCase):
    def setUp(self):
        self.root = repo({**TREE, "docs/rules/kernels/uniform-switch.md": RULE, "docs/specs/carry/launch.md": SPEC})
        state = tempfile.mkdtemp()
        patch = mock.patch.dict(os.environ, {"FSLA_RULES_STATE": state})
        patch.start()
        self.addCleanup(patch.stop)

    def call(self, path: str, session="s1", agent=None, tool="Edit", event="PreToolUse", source=None) -> str:
        call = {"session_id": session, "hook_event_name": event, "tool_name": tool,
                "tool_input": {"file_path": str(self.root / path)}}
        if agent:
            call["agent_id"] = agent
        if source:
            call["source"] = source
        return "\n".join(run_parts(self.root, call))

    def test_the_first_edit_shows_every_doc_in_full(self):
        shown = self.call("src/carry/carry.cuh")
        self.assertIn("== rule kernels/uniform-switch: Every CTA-uniform", shown)
        self.assertIn("uniform_switch(arm, ...)", shown)
        self.assertIn("(enforced by //tools:drift_guards)", shown)
        self.assertIn("== spec carry/launch: The carry launches", shown)
        self.assertIn("latency hiding is the kernel's job", shown)
        self.assertIn("documentation/fresh-with-every-change", shown)

    def test_once_a_session_never_again(self):
        self.assertTrue(self.call("src/carry/carry.cuh"))
        self.assertEqual(self.call("src/carry/carry.cuh"), "")
        #: another path in the same docs' scope shows nothing; one in a new doc's scope shows that doc alone
        self.assertEqual(self.call("src/intra/intra.cuh"), "")
        readme = self.call("README.md")
        self.assertIn("documentation/current-state", readme)
        self.assertNotIn("fresh-with-every-change", readme)

    def test_each_agent_and_session_its_own(self):
        self.assertTrue(self.call("src/carry/carry.cuh"))
        self.assertIn("kernels/uniform-switch", self.call("src/carry/carry.cuh", agent="a1"))
        self.assertEqual(self.call("src/carry/carry.cuh", agent="a1"), "")
        self.assertIn("kernels/uniform-switch", self.call("src/carry/carry.cuh", session="s2"))

    def test_a_subagent_gets_one_line_a_doc_with_its_path_and_the_main_thread_the_full_text(self):
        main = self.call("src/carry/carry.cuh")
        self.assertIn("uniform_switch(arm, ...)", main)
        agent = self.call("src/carry/carry.cuh", agent="a1")
        self.assertIn("rule kernels/uniform-switch: Every CTA-uniform", agent)
        self.assertIn("(docs/rules/kernels/uniform-switch.md)", agent)
        self.assertIn("spec carry/launch: The carry launches", agent)
        self.assertIn("(docs/specs/carry/launch.md)", agent)
        self.assertIn("the full text is at the path", agent)
        self.assertNotIn("uniform_switch(arm, ...)", agent)
        self.assertNotIn("latency hiding is the kernel's job", agent)
        self.assertNotIn("(enforced by", agent)
        #: a doc's line is shown once to an agent
        self.assertEqual(self.call("src/carry/carry.cuh", agent="a1"), "")

    def test_a_subagent_gets_a_doc_that_says_subagent_full_whole_and_the_rest_one_line(self):
        full = self.root / "docs/specs/carry/launch.md"
        full.write_text(full.read_text().replace("applies-to:", "subagent: full\napplies-to:"))
        agent = self.call("src/carry/carry.cuh", agent="a1")
        #: the flagged spec in full (its body), the plain rule one line
        self.assertIn("latency hiding is the kernel's job", agent)
        self.assertIn("rule kernels/uniform-switch: Every CTA-uniform", agent)
        self.assertIn("(docs/rules/kernels/uniform-switch.md)", agent)
        self.assertNotIn("uniform_switch(arm, ...)", agent)
        #: marked shown once, as the main thread's is
        self.assertEqual(self.call("src/carry/carry.cuh", agent="a1"), "")
        #: the main thread gets both in full
        main = self.call("src/carry/carry.cuh")
        self.assertIn("latency hiding is the kernel's job", main)
        self.assertIn("uniform_switch(arm, ...)", main)
        #: an edit shows it again; a compaction of the subagent is its own
        full.write_text(full.read_text().replace("one CTA an SM", "one CTA an SM, persistent"))
        self.assertIn("persistent", self.call("src/carry/carry.cuh", agent="a1"))

    def test_a_compaction_shows_them_again(self):
        self.assertTrue(self.call("src/carry/carry.cuh"))
        self.assertTrue(self.call("src/carry/carry.cuh", agent="a1"))
        self.assertEqual(self.call("", event="SessionStart", tool=None, source="compact"), "")
        self.assertIn("kernels/uniform-switch", self.call("src/carry/carry.cuh"))
        #: the main thread's compaction leaves the subagent's context, and its shown set, alone
        self.assertEqual(self.call("src/carry/carry.cuh", agent="a1"), "")

    def test_a_resume_keeps_the_shown_set(self):
        self.assertTrue(self.call("src/carry/carry.cuh"))
        self.call("", event="SessionStart", tool=None, source="resume")
        self.assertEqual(self.call("src/carry/carry.cuh"), "")

    def test_an_edited_doc_is_shown_again(self):
        self.assertTrue(self.call("src/carry/carry.cuh"))
        doc = self.root / "docs/specs/carry/launch.md"
        doc.write_text(doc.read_text().replace("one CTA an SM", "one CTA an SM, persistent"))
        shown = self.call("src/carry/carry.cuh")
        self.assertIn("carry/launch", shown)
        self.assertNotIn("kernels/uniform-switch", shown)

    def test_nothing_for_a_path_outside_the_repository(self):
        self.assertEqual(self.call("../elsewhere/x.cuh"), "")

    def reference(self, tool: str, tool_input: dict, cwd: Path | None = None, session="s1", agent=None) -> str:
        """The context the hook gives a call of any tool, from its recorded input."""
        call = {"session_id": session, "hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": tool_input,
                "cwd": str(cwd or self.root)}
        if agent:
            call["agent_id"] = agent
        return "\n".join(run_parts(self.root, call))

    def test_a_bash_heredoc_that_rewrites_a_file_the_command_names_shows_the_docs(self):
        command = (f"python3 - {self.root}/src/carry/carry.cuh <<'EOF'\nimport pathlib, sys\np = pathlib.Path(sys.argv[1])\n"
                   "p.write_text(p.read_text().replace('a', 'b'))\nEOF")
        shown = self.reference("Bash", {"command": command}, cwd=Path("/"))
        self.assertIn("RULES AND SPECS FOR src/carry/carry.cuh", shown)
        self.assertIn("== rule kernels/uniform-switch", shown)

    def test_what_the_body_of_an_inline_script_or_a_message_names_shows_nothing(self):
        for command in (f"python3 - <<'EOF'\nimport pathlib\np = pathlib.Path('{self.root}/src/carry/carry.cuh')\nEOF",
                        f"python3 -c \"open('{self.root}/src/carry/carry.cuh')\"",
                        f"bash -c 'cat {self.root}/src/carry/carry.cuh'",
                        f"git commit -m 'fix {self.root}/src/carry/carry.cuh'",
                        "python3 - <<'EOF'\ng.pieces = SHARE * 2 / kLineBytes;\n  g.half_level = 0;\nEOF"):
            with self.subTest(command):
                self.assertEqual(self.reference("Bash", {"command": command}, cwd=Path("/")), "")

    def test_a_sed_a_checkout_a_read_a_grep_and_an_edit_each_show_the_docs(self):
        inputs = {
            "sed": ("Bash", {"command": "sed -i 's/a/b/' src/carry/carry.cuh"}),
            "checkout": ("Bash", {"command": "git checkout -- src/carry/carry.cuh"}),
            "read": ("Read", {"file_path": str(self.root / "src/carry/carry.cuh")}),
            "grep": ("Grep", {"pattern": "uniform", "path": str(self.root / "src/carry")}),
            "glob": ("Glob", {"pattern": "src/**/*.cuh"}),
            "edit": ("Edit", {"file_path": str(self.root / "src/carry/carry.cuh"), "old_string": "a", "new_string": "b"}),
            "mcp": ("mcp__x__y", {"nested": {"files": ["src/intra/intra.cuh"]}}),
        }
        for name, (tool, tool_input) in inputs.items():
            with self.subTest(name), mock.patch.dict(os.environ, {"FSLA_RULES_STATE": tempfile.mkdtemp()}):
                shown = self.reference(tool, tool_input)
                self.assertIn("kernels/uniform-switch", shown)

    def test_paths_relative_to_a_cd_and_a_git_dash_c_directory_are_the_repository_s(self):
        shown = self.reference("Bash", {"command": f"cd {self.root}/src && cat carry/carry.cuh"}, cwd=Path("/"))
        self.assertIn("(src, src/carry/carry.cuh)", shown)
        with mock.patch.dict(os.environ, {"FSLA_RULES_STATE": tempfile.mkdtemp()}):
            shown = self.reference("Bash", {"command": f"git -C {self.root} diff -- src/intra/intra.cuh"}, cwd=Path("/"))
            self.assertIn("RULES AND SPECS FOR src/intra/intra.cuh", shown)

    def test_a_call_that_names_no_file_of_the_repository_shows_nothing(self):
        for command in ("echo hello", "nvidia-smi -L", "ls /tmp", "python3 -c 'print(1)'", "cat ../elsewhere/a.cuh"):
            self.assertEqual(self.reference("Bash", {"command": command}), "", command)
        other = Path(tempfile.mkdtemp())
        self.assertEqual(self.reference("Read", {"file_path": str(other / "src/carry/carry.cuh")}), "")

    def test_the_same_path_twice_shows_once(self):
        first = self.reference("Bash", {"command": "cat src/carry/carry.cuh"})
        self.assertIn("kernels/uniform-switch", first)
        self.assertEqual(self.reference("Read", {"file_path": str(self.root / "src/carry/carry.cuh")}), "")
        self.assertEqual(self.call("src/carry/carry.cuh"), "")
        again = self.reference("Bash", {"command": "cat src/carry/carry.cuh"}, agent="a1")
        self.assertTrue(again.startswith("RULES AND SPECS FOR "))

    def test_a_call_naming_forty_files_shows_each_distinct_doc_once_and_names_the_files_it_covers(self):
        for n in range(40):
            (self.root / f"src/many/k{n}.cuh").parent.mkdir(exist_ok=True)
            (self.root / f"src/many/k{n}.cuh").write_text("")
        names = " ".join(f"src/many/k{n}.cuh" for n in range(40))
        shown = self.reference("Bash", {"command": f"wc -l {names}"})
        self.assertEqual(shown.count("== rule kernels/uniform-switch"), 1)
        self.assertEqual(shown.count("== rule documentation/fresh-with-every-change"), 1)
        self.assertEqual(shown.count("RULES AND SPECS FOR"), 1)
        self.assertIn("40 PATHS", shown)
        self.assertIn("and 34 more", shown)
        self.assertNotIn("src/many/k39.cuh", shown)
        self.assertEqual(self.reference("Bash", {"command": f"wc -l {names}"}), "")

    def test_a_referenced_directory_or_glob_shows_the_docs_that_reach_into_it(self):
        shown = self.reference("Grep", {"pattern": "x", "path": str(self.root / "src")})
        self.assertIn("kernels/uniform-switch", shown)
        self.assertIn("carry/launch", shown)
        with mock.patch.dict(os.environ, {"FSLA_RULES_STATE": tempfile.mkdtemp()}):
            shown = self.reference("Grep", {"pattern": "x", "glob": "docs/guides/*.md"})
            self.assertNotIn("== rule kernels/uniform-switch", shown)
            self.assertIn("== rule documentation/current-state", shown)

    def test_a_worktree_of_the_repository_is_its_own_root(self):
        other = repo({**TREE, "docs/rules/kernels/uniform-switch.md": RULE.replace("Every CTA", "Each CTA")})
        call = {"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": f"cat {other}/src/carry/carry.cuh"},
                "cwd": str(self.root)}
        self.assertIn("Each CTA-uniform", "\n".join(run_parts(other, call)))
        self.assertEqual(run_parts(self.root, call), [])

    def test_one_call_into_two_checkouts_gives_each_checkout_its_own_slices(self):
        other = repo({**TREE, "docs/rules/kernels/uniform-switch.md": RULE.replace("Every CTA", "Each CTA")})
        mine = repo({**TREE, "docs/rules/kernels/uniform-switch.md": RULE})
        call = {"session_id": "s1", "tool_name": "Bash", "cwd": str(mine),
                "tool_input": {"command": f"cat {other}/src/carry/carry.cuh src/carry/carry.cuh"}}
        said = {other: [], mine: []}
        for part in range(PARTS):  # the dispatcher runs each checkout's hook in every part, the parts interleaved
            for root in (other, mine):
                out = io.StringIO()
                with mock.patch.dict(os.environ, {"FSLA_HOOK_PART": str(part), "FSLA_HOOK_PARTS": str(PARTS)}), \
                        redirect_stdout(out):
                    hook_main(root, io.StringIO(json.dumps(call)))
                said[root].append(out.getvalue())
        self.assertIn("Each CTA-uniform", "".join(said[other]))
        self.assertNotIn("Every CTA-uniform", "".join(said[other]))
        self.assertIn("Every CTA-uniform", "".join(said[mine]))

    def test_an_error_in_reading_the_call_shows_nothing(self):
        for bad in ({"tool_input": 7}, {"tool_input": {"command": ["x"]}, "tool_name": "Bash"}):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(hook_main(self.root, io.StringIO(json.dumps(bad))), 0)
            self.assertEqual(out.getvalue(), "")

    def test_a_broken_call_says_nothing(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(hook_main(self.root, io.StringIO("not json")), 0)
        self.assertEqual(out.getvalue(), "")


def big_doc(ident: str, glob: str, paragraphs: int, kind: str = "rule") -> str:
    head = f"---\nid: {ident}\n{kind}: Statement of {ident}.\napplies-to: {glob}\n"
    if kind == "rule":
        head += "enforced-by: review: a reading\n"
    body = "".join(f"## {ident} part {n}\n\n"
                   + "".join(f"Paragraph {m} of section {n}: " + "word " * 60 + "\n\n" for m in range(4))
                   for n in range(paragraphs))
    if kind == "spec":
        return head + "---\n## What\n\n" + body + "## Why\n\nx\n"
    return head + "---\n## Good\n\n" + body + "## Bad\n\nx\n"


class Slices(unittest.TestCase):
    """A block over one slice goes out as several, each under the harness's cap, never marking shown what it did not carry."""

    def setUp(self):
        self.root = repo({**TREE, **{f"docs/rules/area/r{n}.md": big_doc(f"area/r{n}", "src/**/*.cuh", 3) for n in range(8)},
                          "docs/specs/carry/long.md": big_doc("carry/long", "src/carry/*.cuh", 14, "spec")})
        patch = mock.patch.dict(os.environ, {"FSLA_RULES_STATE": tempfile.mkdtemp()})
        patch.start()
        self.addCleanup(patch.stop)
        self.call = {"session_id": "s1", "hook_event_name": "PreToolUse", "tool_name": "Read",
                     "tool_input": {"file_path": str(self.root / "src/carry/carry.cuh")}}

    def test_a_block_over_one_slice_arrives_as_slices_each_under_the_cap_that_carry_every_doc_whole(self):
        slices = run_parts(self.root, self.call, 12)
        self.assertGreater(len(slices), 1)
        self.assertTrue(all(len(s) < 10_000 for s in slices), [len(s) for s in slices])
        text = "\n".join(slices)
        self.assertNotIn("NOT DELIVERED", text)
        for n in range(8):
            self.assertEqual(len(re.findall(rf"^== rule area/r{n}(?: \(piece 1 of \d+\))?:", text, re.M)), 1)
            self.assertIn("Paragraph 3 of section 2: ", text)
        self.assertEqual(run_parts(self.root, self.call, 12), [])

    def test_a_doc_longer_than_a_slice_is_cut_at_its_headings_into_pieces_that_each_stand_alone(self):
        slices = run_parts(self.root, self.call, 12)
        text = "\n".join(slices)
        self.assertGreater(text.count("== spec carry/long"), 1, [(len(s), s[:200], s[-300:]) for s in slices])
        self.assertNotIn("(continues)", text)
        self.assertNotIn("(continued)", text)
        pieces = re.findall(r"^== spec carry/long \(piece (\d+) of (\d+)\): Statement of carry/long\.$", text, re.M)
        self.assertEqual(sorted(int(n) for n, _ in pieces), list(range(1, len(pieces) + 1)))
        self.assertEqual({int(m) for _, m in pieces}, {len(pieces)})
        for n in range(14):
            self.assertEqual(text.count(f"## carry/long part {n}\n"), 1)
        self.assertIn("Paragraph 3 of section 13", text)

    def test_slices_arrive_in_no_fixed_order_so_each_opens_with_a_header_and_every_piece_names_its_doc(self):
        slices = run_parts(self.root, self.call, 12)
        for number, one in enumerate(slices):
            with self.subTest(number):
                self.assertIn("any order", one.split("\n")[0])
                body = one.split("\n", 1)[1].lstrip("\n")
                self.assertTrue(body.startswith("== "), body[:80])
                for piece in re.split(r"\n(?=== (?:rule|spec) )", "\n" + body):
                    if piece.strip() and not piece.startswith("\nNOT DELIVERED"):
                        self.assertRegex(piece.strip().split("\n")[0], r"^== (rule|spec) \S+( \(piece \d+ of \d+\))?: ")
        scrambled = "\n".join(reversed(slices))
        for n in range(14):
            self.assertEqual(scrambled.count(f"## carry/long part {n}\n"), 1)

    def test_a_kernel_header_and_its_build_file_edited_together_get_every_doc_whole_in_the_slices_the_docs_derive(self):
        from fsla_devtools.rules import load, tracked
        from fsla_devtools.rules.hook import largest_block, parts_for

        tree = {**TREE, "csrc/carry/carry.cuh": "", "csrc/carry/BUILD.bazel": "", "csrc/intra/BUILD.bazel": ""}
        tree.update({f"docs/specs/kernel/s{n}.md": big_doc(f"kernel/s{n}", "csrc/**", 9, "spec") for n in range(3)})
        tree.update({f"docs/rules/kernel/r{n}.md": big_doc(f"kernel/r{n}", "csrc/**/*.cuh", 4) for n in range(6)})
        root = repo(tree)
        with mock.patch.dict(os.environ, {"FSLA_RULES_STATE": tempfile.mkdtemp()}):
            docs, _ = load(root)
            size, _ = largest_block(docs, tracked(root))
            parts = parts_for(size)
            call = {"session_id": "s1", "hook_event_name": "PreToolUse", "tool_name": "Bash", "cwd": str(root),
                    "tool_input": {"command": "git add csrc/carry/carry.cuh csrc/carry/BUILD.bazel"}}
            slices = run_parts(root, call, parts)
        text = "\n".join(slices)
        self.assertNotIn("NOT DELIVERED", text)
        self.assertLessEqual(len(slices), parts)
        for ident in [f"spec kernel/s{n}" for n in range(3)] + [f"rule kernel/r{n}" for n in range(6)] + [
                f"rule build/{name}" for name in ("hermetic-actions", "packages", "visibility")]:
            self.assertEqual(len(re.findall(rf"^== {ident}(?: \(piece 1 of \d+\))?:", text, re.M)), 1, ident)
        self.assertIn("Paragraph 3 of section 8", text)

    def test_what_the_slices_cannot_carry_is_named_in_the_last_and_not_marked_shown(self):
        slices = run_parts(self.root, self.call, 3)
        self.assertTrue(all(len(s) < 10_000 for s in slices))
        self.assertIn("NOT DELIVERED", slices[-1])
        left = [n for n in range(8) if f"area/r{n} (docs/rules/area/r{n}.md)" in slices[-1]]
        self.assertTrue(left)
        for n in left:
            self.assertNotRegex("\n".join(slices), rf"== rule area/r{n}[ :]")
        #: a later call that names the file shows them (the delivered ones are not shown again)
        again = "\n".join(run_parts(self.root, self.call, 12))
        for n in left:
            self.assertRegex(again, rf"== rule area/r{n}[ :]")
        for n in set(range(8)) - set(left):
            self.assertNotRegex(again, rf"== rule area/r{n}[ :]")

    def test_a_folder_reference_is_held_to_the_same_slices(self):
        folder = {**self.call, "tool_name": "Grep", "tool_input": {"pattern": "x", "path": str(self.root / "src")}}
        slices = run_parts(self.root, folder, 3)
        self.assertTrue(all(len(s) < 10_000 for s in slices))

    def test_nothing_matching_prints_nothing_in_any_part(self):
        call = {**self.call, "tool_name": "Bash", "tool_input": {"command": "bazel --worktree remove"}, "cwd": str(self.root)}
        self.assertEqual(run_parts(self.root, call, 12), [])
        self.assertEqual(os.listdir(Path(os.environ["FSLA_RULES_STATE"]) / "calls") if (
            Path(os.environ["FSLA_RULES_STATE"]) / "calls").is_dir() else [], [])

    def test_the_slices_a_repository_needs_come_from_its_docs(self):
        from fsla_devtools.rules import load, tracked
        from fsla_devtools.rules.hook import largest_block, parts_for

        docs, _ = load(self.root)
        size, path = largest_block(docs, tracked(self.root))
        self.assertEqual(path, "src/carry/carry.cuh")
        self.assertGreater(size, sum(len(d.body) for d in docs if d.applies(path)))
        self.assertEqual(parts_for(1), 2)
        self.assertEqual(parts_for(12_000), 3)
        needed = parts_for(size)
        self.assertNotIn("NOT DELIVERED", "\n".join(run_parts(self.root, self.call, needed)))


def ordered_doc(ident: str, glob: str, order: int | None, kind: str = "spec") -> str:
    """A small doc whose front matter states `order` (none where None)."""
    text = big_doc(ident, glob, 1, kind)
    return text.replace("applies-to:", f"order: {order}\napplies-to:") if order is not None else text


class StatedOrder(unittest.TestCase):
    """`order:` puts the pages that state it first among the docs of their specificity, by it; a page without it is cut
    where it was."""

    def setUp(self):
        patch = mock.patch.dict(os.environ, {"FSLA_RULES_STATE": tempfile.mkdtemp()})
        patch.start()
        self.addCleanup(patch.stop)

    def test_pages_that_state_an_order_come_first_by_it_after_the_more_specific_docs(self):
        root = repo({**TREE,
                     "docs/specs/gpu/index.md": ordered_doc("gpu/index", "src/**", 0),
                     "docs/specs/gpu/layer-two.md": ordered_doc("gpu/layer-two", "src/**", 20),
                     "docs/specs/gpu/layer-one.md": ordered_doc("gpu/layer-one", "src/**", 10),
                     "docs/specs/gpu/thinking.md": ordered_doc("gpu/thinking", "src/**", 90),
                     "docs/specs/gpu/aside.md": ordered_doc("gpu/aside", "src/**", None),
                     "docs/rules/gpu/plain.md": ordered_doc("gpu/plain", "src/**", None, "rule"),
                     "docs/specs/carry/near.md": ordered_doc("carry/near", "src/carry/*.cuh", None)})
        call = {"session_id": "s1", "hook_event_name": "PreToolUse", "tool_name": "Read",
                "tool_input": {"file_path": str(root / "src/carry/carry.cuh")}}
        text = "\n".join(run_parts(root, call, 12))
        seen = [m for m in re.findall(r"^== (?:rule|spec) (\S+?)(?: \(piece \d+ of \d+\))?:", text, re.M)
                if m.startswith(("gpu/", "carry/"))]
        self.assertEqual(list(dict.fromkeys(seen)), ["carry/near", "gpu/index", "gpu/layer-one", "gpu/layer-two",
                                                     "gpu/thinking", "gpu/plain", "gpu/aside"])

    def test_without_an_order_the_ranking_is_the_one_before_it(self):
        docs = [d for d in load(ROOT)[0] if d.order is None]
        for path in ("fsla_devtools/rules/hook.py", "tests/BUILD.bazel", "docs/specs/docs/rules-and-specs.md", "MODULE.bazel"):
            found = [d for d in docs if d.applies(path)]
            by_doc = {d.id: [path] for d in found}
            self.assertEqual(ranked(found, by_doc),
                             sorted(found, key=lambda d: (-specificity(d, by_doc[d.id]), d.kind != "rule", d.id)), path)


DISPATCHER = ROOT / "fsla_devtools" / "hooks" / "dispatcher.py"
#: a checkout's rules hook as `bazel/rules_hook.py` is (the hook's `main` on the checkout), from this tree's package; for
#: the stuck-part test, the part FSLA_TEST_STALL_PART names is held once it has its slice and has marked it
PART_HOOK = """import os, sys, time
sys.path.insert(0, {package!r})
from pathlib import Path
from fsla_devtools.rules import hook
if os.environ.get("FSLA_TEST_ORDER_WAIT"):
    hook.ORDER_WAIT = float(os.environ["FSLA_TEST_ORDER_WAIT"])
if os.environ.get("FSLA_TEST_STALL_PART") == os.environ.get("FSLA_HOOK_PART"):
    marked = hook.mark
    def mark(*args):
        marked(*args)
        time.sleep(float(os.environ["FSLA_TEST_STALL_SECONDS"]))
    hook.mark = mark
sys.exit(hook.main(Path(__file__).resolve().parents[2]))
"""


# The order test holds the parts to slice order on a host whose processes start seconds apart (a CI runner running the
# gate's tests together starts eleven interpreters well past ORDER_WAIT), so it gives each part a wait that covers a late
# start, under the dispatcher's 5 s on a hook; the bound itself is held by the stuck-part test, at ORDER_WAIT.
ORDER_WAIT_LOADED = 4.0


class InSliceOrder(unittest.TestCase):
    """The real dispatcher, run N times together on one call as the user's settings run it (one process a part, in
    parallel), over a checkout whose manifest wires the rules hook in parts: the parts with a slice END in slice order."""

    def setUp(self):
        files = {**TREE, **{f"docs/rules/area/r{n}.md": big_doc(f"area/r{n}", "src/**/*.cuh", 3) for n in range(12)},
                 ".claude/action-hooks.json": json.dumps({"PreToolUse": [
                     {"matcher": ".*", "command": ".claude/hooks/rules.py", "references": True, "parts": True}]}),
                 ".claude/hooks/rules.py": PART_HOOK.format(package=str(ROOT))}
        self.root = repo(files).resolve()
        self.roots = self.root.parent / f"{self.root.name}-roots.json"
        self.roots.write_text(json.dumps([str(self.root)]))
        self.addCleanup(self.roots.unlink)
        self.state = tempfile.mkdtemp()
        from fsla_devtools.rules import tracked
        from fsla_devtools.rules.hook import largest_block, parts_for
        docs, _ = load(self.root)
        self.parts = parts_for(largest_block(docs, tracked(self.root))[0])

    def together(self, session: str, stall: tuple[int, float] | None = None,
                 order_wait: float | None = None) -> list[tuple[int, float, str]]:
        """Every part's dispatcher started at once on one call: (part, seconds from the start to its end, its added
        context), in the order the parts' outputs ended. `order_wait` replaces the hook's bound on the wait for the part
        before (the dispatcher's own 5 s on a hook stays)."""
        call = {"session_id": session, "hook_event_name": "PreToolUse", "tool_name": "Read", "cwd": str(self.root),
                "tool_input": {"file_path": str(self.root / "src/carry/carry.cuh")}}
        env = {**os.environ, "FSLA_RULES_STATE": self.state}
        procs = []
        for part in range(self.parts):
            extra = {"FSLA_TEST_STALL_PART": str(stall[0]), "FSLA_TEST_STALL_SECONDS": str(stall[1])} if stall else {}
            if order_wait is not None:
                extra["FSLA_TEST_ORDER_WAIT"] = str(order_wait)
            procs.append(subprocess.Popen(
                [sys.executable, str(DISPATCHER), "--roots", str(self.roots), "--part", str(part), "--parts",
                 str(self.parts)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env={**env, **extra}))
        start = time.monotonic()
        for proc in procs:
            proc.stdin.write(json.dumps(call).encode())
            proc.stdin.close()
        chosen = selectors.DefaultSelector()
        for part, proc in enumerate(procs):
            chosen.register(proc.stdout, selectors.EVENT_READ, part)
        said = dict.fromkeys(range(self.parts), b"")
        ends = []
        while len(ends) < self.parts:
            ready = chosen.select(timeout=30)
            self.assertTrue(ready, "a part never ended")
            for key, _ in ready:
                data = os.read(key.fileobj.fileno(), 65536)
                if data:
                    said[key.data] += data
                    continue
                chosen.unregister(key.fileobj)
                ends.append((key.data, time.monotonic() - start))
        for proc in procs:
            proc.stdout.close()
            proc.wait()
        return [(part, at, json.loads(said[part])["hookSpecificOutput"]["additionalContext"] if said[part] else "")
                for part, at in ends]

    def test_parts_started_together_end_in_slice_order_every_time(self):
        for repetition in range(20):
            with self.subTest(repetition):
                ends = self.together(f"r{repetition}", order_wait=ORDER_WAIT_LOADED)
                printed = [part for part, _, said in ends if said]
                self.assertGreater(len(printed), 2)
                self.assertEqual(printed, list(range(len(printed))), [(p, round(t, 3)) for p, t, _ in ends])
                for part, _, said in ends:
                    if said:
                        self.assertIn(f"part {part + 1} of {len(printed)}", said.split("\n")[0])
        self.assertEqual([p for p in (Path(self.state) / "calls").iterdir() if p.suffix != ".lock"], [])

    def test_a_stuck_part_holds_the_parts_after_it_no_longer_than_the_bound(self):
        stall = ORDER_WAIT + 2.5
        ends = self.together("stuck", stall=(0, stall))
        printed = {part: at for part, at, said in ends if said}
        self.assertEqual(ends[-1][0], 0, [(p, round(t, 3)) for p, t, _ in ends])
        self.assertGreater(len(printed), 2)
        for part, at in printed.items():
            if part:
                self.assertLess(at, ORDER_WAIT + 2.0, (part, at))
        self.assertGreaterEqual(printed[0], stall)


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
        from fsla_devtools.rules import load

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
