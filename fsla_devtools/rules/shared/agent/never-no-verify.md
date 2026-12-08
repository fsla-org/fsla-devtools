---
id: agent/never-no-verify
rule: A commit or a push never routes around the repository's hooks; a red hook is fixed, not skipped.
applies-to:
  - "**"
enforced-by: .claude/hooks/no_verify.py, where a repository carries it (refuses `--no-verify`, `git commit -n` and `git -c core.hooksPath=...`); review elsewhere
---
A commit bypasses the hooks only with the owner's explicit authorization for that commit
(`NO_VERIFY_AUTHORIZED=<the owner's words>` in the command). The pre-commit hook runs the content tripwire over the staged
diff and then the checks tagged `commit` (fsla-devtools' docs/guides/gate.md, the commit hook), and REFUSES the commit where
either fails: the agent fixes the check it names (its rerun command is printed) and commits again. Nothing lands on a
repository's default branch except through its merge queue.

## Good

The pre-commit hook refuses the staged diff; the agent fixes what it names and commits again.

## Bad

```
git commit --no-verify -m "wip"
```
