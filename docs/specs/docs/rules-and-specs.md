---
id: docs/rules-and-specs
spec: A rule or a spec is one file with a front matter, the shared rules live once here, and the gate's check and the rules hook read the same files.
applies-to:
  - "fsla_devtools/rules/**"
  - "bazel/private/repo/rules_code.bzl"
---
## What

### The rules and specifications

A repository's docs are three kinds: guides (plain pages under docs/guides/: how to do a thing properly), rules (under
docs/rules/, by area: what every change in their paths must do) and specifications (under docs/specs/, by topic: what
something is and why it is so). `fsla_devtools.rules` holds the form of a rule and a spec, the rules every repository
shares, the check each gate runs, the rules hook and the one-liners for a brief. A rule or spec is one file, a front
matter and then its body:

```
---
id: kernels/uniform-switch
rule: Every CTA-uniform branch on structure is a uniform switch over a generated set.
applies-to:
  - "csrc/src/**"
enforced-by: //tools/lint:drift_guards
guide: docs/guides/switches.md
---
## Good
...
## Bad
...
```

`id` is lowercase words joined by `-` and `/`, unique among the repository's docs and the shared rules. `rule:` or
`spec:` (exactly one: the file's kind, whose folder it sits in) is the one-line statement, which a brief shows alone.
`applies-to` is the paths it governs, globs from the repository's root (`*` within a path segment, `**` across segments,
`?` one character), as a list or one glob inline. A rule's `enforced-by` names the gate, lint or hook target that
enforces it, or `review:` and why it cannot be mechanical. `guide` (optional) names the guide holding the how. `order`
(optional, a rule's or a spec's) is an integer, the page's place in the reading order of a set of pages, which the rules
hook cuts its slices in (below); anything but an integer is refused. `subagent` (optional, a rule's or a spec's) is `full`
or absent: a doc that says `subagent: full` is delivered to a subagent whole, where every other doc is one line to it
(below); any other value is refused. A rule's
body holds a `## Good` and a `## Bad` example, a spec's a `## What` and a `## Why`; every why a spec states is its
owner's.

**The shared rules** live once, in `fsla_devtools/rules/shared/` (the documentation rules: a doc states the current
state only, a change keeps true the docs it touches, docs have the form above; the agent rules: answer before building, briefs, no polling waits, never
`--no-verify`, refuse and not choose; the Bazel rules, fifteen pages under `shared/build/` that apply to every repository's BUILD files, `.bzl` files, `.bazelrc` and `MODULE.bazel`, their `enforced-by` naming each repository's own `repo_checks` target of the check; and that the process stays out of the repository), and apply in every repository beside its
own; a shared glob that matches nothing in a repository does not apply there. The GPU execution reference is
forty-five shared pages under `shared/gpu/` (an index, the five layers and how to think, each a page with an `order:` 0 to 44), which
describe Hopper and whose globs name Hopper's paths alone: a kernel's Hopper implementation of fsla (`csrc/fsla/src/**/hopper/**`), its Hopper
implementation spec (`docs/specs/kernels/**/hopper.md`), and the sm_90a probe sources of warpline (`probes/sm90a.cu`, `probes/common/wgmma.cuh`):
the pages apply only where a path matches, so work on another architecture's sources carries none of them, and a block that touches a Hopper
source carries all of them in reading order.

**The check**, `python -m fsla_devtools.rules check` (this workspace's `rules` test, and every repository's: a
`checkout_test` of the command on its environment, in the checkout, or, in a workspace with no environment of this module's,
`rules_test` over the `rules` tag's copy of the code, in the checkout; tagged `lint` and `commit`), refuses a file out of form, a doc outside its kind's folder, a
guide the tree does not hold, an id two docs carry, and a glob of the repository's own docs that matches no tracked file
(a stale path). A refusal is a line `RULES REFUSED: path: what`.

**The rules hook**, `python -m fsla_devtools.rules hook` (the call on stdin): on ANY tool call that references a path of the
repository, every rule and spec whose globs match it is put in the agent's context in full -- the statement, the
enforcement, the guide, the body -- once a session and agent. To a SUBAGENT (a call that carries an `agent_id`; its context is
small) each doc is ONE LINE instead, `<kind> <id>: <statement> (<path of the doc>)` (the line `for` prints, plus the path), under a
one-line header saying the full text is at each path and is read where the line is relevant to the change; a doc whose line was
shown is marked shown for that agent. The main thread (no `agent_id`) gets the full text. A doc whose front matter says
`subagent: full` is the exception: a subagent gets its full text, in the same slices, order, marks, once a session and agent,
re-delivery after a compaction and on a changed content as the main thread (its text, never its line, is what is marked shown);
the other docs of the same call stay one line. The field is for a doc whose text an agent must imitate or hold exactly, not
describe (writing samples), and a rule or a spec may carry it; a guide (a plain page, no front matter) is never delivered by the hook. A call references a path only where the call USES IT AS A PARAMETER
(`fsla_devtools.hooks.dispatcher.referenced`): a tool field whose job is to name a path (a Read's, an Edit's or a NotebookEdit's
`file_path` or `notebook_path`, a Grep's `path` and `glob`, a Glob's `pattern`); in a Bash command an argument of a command, a
redirection's target, a `cd` / `pushd` / `git -C` directory (`cd dir && tool file` takes both against the call's directory). The
text a command carries is never read for paths: not a heredoc body, not the script of `python3 -c '...'`, `perl -e` or `bash -c "..."`,
not a message (`git commit -m "..."`), not a quoted argument of several words, and no string of a tool's input but the fields that
name a path (an Agent's prompt names none). A path only a script body names is missed on purpose: the agent's next direct touch of
the file matches. NOT a reference: the program a command runs (`bazel`, `python3`, after
`cd x &&`, `;`, `|`, `timeout N`, `env VAR=..`, `sudo`, `xargs`, `time`, `nohup`), a subcommand or a flag, a branch
(`git checkout -b bazel`), a word of prose that equals a name, a Bazel label (`//pkg:target`
names a build target, not a file; a target's docs reach the agent by the files an edit or a read names), a URL. A plain word
(no `/`, no extension) names a folder only as an argument of a command that takes paths (`ls bazel`, `git add -- bazel`) and a
file only where one of that name is beside the call. Relative paths are taken against the call's working directory, each
directory a command `cd`s into and each `git -C` directory. Nothing is run: the command line is read. A pattern that is only wildcards, with no directory part and no literal stem (`*`, `*.log`, `**/*`, `?`), names no place and
is no reference (a Glob's `pattern` and a Grep's `glob` too, unless a `path` anchors it); `docs/rules/*.md` is the folder
`docs/rules`, and `/abs/dir/*.out` the directory `/abs/dir`, a reference only inside a listed checkout. Where it is unclear whether a
argument of the command line names a path it is taken: over-matching in the arguments is accepted. A referenced
directory or glob (`csrc/`, `csrc/**/*.cu`) shows the docs whose globs reach under it, in the same slices. A call that names no path of the
repository shows nothing, and an error in reading a call shows nothing and lets the call through.

One call that references many paths shows each DISTINCT doc once, never a block a path: the block's header counts the paths
and each doc names the ones it covers, at most six of them and the count of the rest. A call is read for at most 400
distinct paths and 400,000 characters of text.

**Delivered whole, in slices.** Claude Code saves a hook's added context over 10,000 characters to a file and gives the agent
a 2,000-character preview with the path (no setting raises it; each hook output is measured on its own, and all of the
outputs of one event are given). So the block of a call goes out as N slices, each under 8,000 characters: the user's settings
run the dispatcher N times (`--part I --parts N`), each run runs the hooks marked `"parts": true` in the manifest, and part I
prints slice I (the first part to run builds the block and marks the docs shown; the others read it from a small file of the
state folder, keyed by the call and the checkout, that the last one removes; a part with no slice prints nothing). The slices are cut at doc
boundaries IN THE BLOCK'S ORDER (`fsla_devtools.rules.hook.ranked`): most specific docs first (a doc whose globs name the file
or its folder before a repository-wide one); among the docs of one specificity, the pages whose front matter states `order:`
first, lowest first, then the pages that state none; each tie rules before specs, then by id. So a set of pages that shares
its globs states its reading order (an index page first, then each layer's pages, then how to think about them), a page with
no `order:` is ranked by specificity, kind and id alone, and no `order:` lifts a page above a more specific doc. A doc longer
than a slice, or one that must fill the room a slice has left, is cut at its section headings (then its blank lines), never
mid-paragraph.

THE PARTS END IN SLICE ORDER. The N hook entries run in parallel and the harness gives their outputs as each ends, so part I
ends only after part I-1 has ended. The process the harness starts for a part is the dispatcher's run, the hook's parent: a
part that holds a slice with another after it marks that process (its id and its start time, a small file of the call's
state folder, `calls/<call>.<block>.<I>`), and part I > 0 waits for the mark of part I-1 and then for the process it names to
end (Linux's `pidfd_open`; elsewhere a look every 2 ms), and only then prints. THE WAIT IS BOUNDED: `ORDER_WAIT`, 2 seconds
from when the part holds its slice (the dispatcher gives a hook 5 s, the user's settings give a hook entry 10 s), after
which the part prints anyway, so a stuck or failed part holds the parts after it for at most that and never hangs a tool
call. A part with no slice returns at once (the parts with slices are the first ones, so no part waits for it), one process
that runs several parts in turn waits for none, and a part's process exits as soon as it has printed. Only a call that
shows a block pays: each link of the chain costs one process's end, some 5 to 10 ms on the desk, so a block of 34 slices
ends about a tenth to a fifth of a second later than unordered parts would (the budget: under one second). The tests hold
that the parts' processes end in slice order and that a stuck part holds the others no longer than the bound; that the
harness then shows the outputs in the order their hooks ended is its behaviour, which no desk test observes.

Ordered delivery is a help, never a dependency: the slices may still arrive in any order (a harness that orders outputs
otherwise, a part past its bound), so every slice stands alone: it says so in its header, and every
piece of a doc cut across slices opens with the doc's kind, id and statement and its place (`piece 2 of 5`), carries whole
sections, and says nothing of continuing or continued. A doc is marked shown only when its whole text went out
in a slice. What N slices cannot carry is named in the last slice (the docs and their pages) and left unmarked, so a later
call that names its file shows it. N is not typed: `init` computes it from the docs of every repository of the machine (the
largest block any one tracked file gets, divided by 6,000 characters, rounded up, plus one slice), `check` has a row that
the installed N is the one the docs need now, and each repository's rules check prints its largest block and the file that
gets it (`rules: the largest block a file gets is ...`), so a page that makes a block jump is seen in the change that adds it.
The first slice leaves 1,400 characters for the context the call's other hooks add (cut to whole lines past that). The shown set is one file per (session id,
agent id) under `$XDG_STATE_HOME/fsla-devtools/rules/` (`~/.local/state` without it; `FSLA_RULES_STATE` names another
folder): a subagent's call carries its parent's session id and its own `agent_id`, the main thread's none, so whichever
tool or repository first references a path, the docs are shown once to each agent until its compaction. A doc is
keyed by its id and its content's digest, so one edited since it was shown is shown again. On SessionStart with source
`compact` the hook clears the compacted agent's set, so the next call that references an in-scope path shows the docs again. A
repository wires it through its hook dispatcher, for PreToolUse (every tool, `"matcher": ".*"`, with `"references": true` and `"parts": true`:
the dispatcher then runs it in a checkout a call merely references, in every part) and SessionStart, as a script of
its checkout that runs the hook from the fsla-devtools commit the checkout pins (the front door stub's `devtools`); it is `bazel/rules_hook.py` byte for byte, which the repository's `hook_rules` check holds:

```python
#!/usr/bin/env python3
"""The rules and specs edit hook: fsla_devtools.rules' hook, from the fsla-devtools commit this checkout pins. This is
fsla-devtools' one copy (`bazel/rules_hook.py`); every repository's `.claude/hooks/rules.py` is this file byte for byte."""
import importlib.util
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
loader = SourceFileLoader("front_door_stub", str(ROOT / "bazel" / "bazel"))
stub = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
loader.exec_module(stub)
sys.path.insert(0, str(stub.devtools(ROOT)))
from fsla_devtools.rules import hook  # noqa: E402

sys.exit(hook.main(ROOT))
```

**The one-liners for a brief**: `python -m fsla_devtools.rules for PATH...` prints `<kind> <id>: <statement>` for every
rule and spec applying to the paths (a directory: to any tracked file under it); `--root` names the repository when the
command runs outside it.

## Why

Blake (2026-12-01): "i think we can fold explanations and specifications into one class of docs, just called specifications. and we say specifications must contain explanations of why they are the way they are, and the why must come from / be approved by me, not vibed by an agent".

Blake (2026-12-01): "ok then we dont need a parallel tree, we can just have like specs/kernels specs/interface etc".

Blake (2026-12-09), on the GPU reference put in the agent's context as pages when kernel work starts, "the whole layers
built up": "can we split it into atomic sections and inject each" and "can our hooks coordinate".

Blake (2026-12-13), after five agents ran out of context on injected rule text (an agent could receive some 390 KB, 100k tokens,
because wide globs make nearly every doc apply to a layout change): "ok to inject the one line for sub agents".

Blake (2026-12-15), on the paper's writing samples, which every drafting agent must receive in full because models imitate text, not
descriptions: "Ok go add the sub agent full thing".
