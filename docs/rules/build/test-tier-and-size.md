---
id: build/test-tier-and-size
rule: Every test states its tier tag and its `size`, and `manual` marks only a test that must stay out of wildcards, with a specific tag beside it saying why.
applies-to:
  - "**/BUILD.bazel"
  - "**/*.bzl"
enforced-by: review: a test with no `size` or no tier tag is read in the change (a query over the test rules shows one)
guide: docs/guides/gate.md
---
The tier tags are `lint`, `commit`, `check`, `unit`, `integration` and `oracle`, and `gpu` for a device (docs/guides/gate.md,
"The tags"); a macro that makes tests sets its tier, and a call states `size`. The reason tags beside `manual` say what keeps a
test out of wildcards: `lane` (a device lane a person runs when a stage completes), `search` (a drawn arm that reruns with fresh
randomness), `needs-pytest` (a test this workspace's environment cannot run).

## Good

```
unit_test(name = "test_agent", size = "small", cmd = [...], data = [...])        # `unit`, small
comparison(name = "oracle", ..., size = "medium", tags = ["oracle"])
```

## Bad

```
tool_test(name = "check", python = ":python", tool = "check.py")                 # no tier tag, no size
pytest_tier(name = "arms", tests = ["t.py"], tags = ["manual"])                  # manual with no tag saying why
```
