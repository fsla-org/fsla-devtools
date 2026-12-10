---
id: structure/ownership
rule: A job lives in the repository that owns it, once, derived where it can be and on one path; a job in the wrong repository moves to its owner.
applies-to:
  - "bazel/**"
  - "fsla_devtools/**"
enforced-by: //:checks.stray_files in every repository (every tracked file belongs to a target or to a listed exemption with its reason); fsla's //:ratchet_ownership (fsla holds no code that runs or parses the disassembler or the profiler, and imports warpline only through its Bazel rules); review: the rest of the table below
---
Every repository cites this page; it is the one statement of who owns what.

## The table

| Repository | Owns |
|---|---|
| fsla | the kernels, their sources, the op's Python, and the declarations beside each kernel (its descriptors, its arms' allowed findings, its measurements, its work function); nothing generic |
| warpline | everything that reads or judges compiled code or a profile: the SASS model and rules, the static and run manifests and their checkers, floors and bounds, sessions and overlap, regions, the stamp recorder |
| fsla-devtools | the build graph's machinery for every repository: the front door, the router and the GPU boxes, the gate, the Python environment, the timing harness, the results store, hooks and the tripwire, worktrees, and every lint that is not about a repository's own kernels |
| fsla-bench | benchmarks against baselines |
| fsla-results | stored data only |

## The four consequences

1. **A job in the wrong repository moves to its owner**, even where the owner lacks it today: the answer to "the owner does not do that yet" is to build it there, never to keep it here. Checked by fsla's `//:ratchet_ownership` for the one case a tool can see (a disassembler or profiler run or parsed in fsla, warpline imported outside fsla's Bazel rules), and by review for the rest.
2. **A wrapper goes, and its bit of policy moves to the owner.** A script that calls the owner's tool and adds a rule of its own is deleted; the rule becomes the owner's check. Checked by review.
3. **Nothing is hand-kept that can be derived.** A side file, a list of names, a table, a copy of generated output or a range or count typed by hand is derived from what it describes, or the test that keeps it in step is the sign it should be. Checked by review.
4. **One path.** No twin, no fallback, no convenience duplicate: a job has one way to run, and it is an ordinary Bazel target on the graph's environment. Checked by `//:checks.stray_files` (a file no target names is stray) and by review.

## Good

A check that reads a kernel's compiled code is a rule in warpline, and fsla declares only what the kernel allows.

## Bad

A script in fsla that runs the disassembler and counts opcodes; a `tools/` wrapper around a warpline command that adds its own threshold.
