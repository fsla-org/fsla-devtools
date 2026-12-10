---
id: build/bazelrc
rule: `.bazelrc` holds named configurations and names no machine, and a user's overrides are imported last.
applies-to:
  - ".bazelrc"
  - "**/*.bazelrc"
enforced-by: the `hermetic` check of each repository's `repo_checks` (`//:checks.hermetic`; reads `.bazelrc` for the sandbox flags a hermetic workspace holds); review: a machine's name or path in a configuration
---
A flag a command needs is a `--config=<name>` (`gate`), a path, a host or a device is the machine's dev config, which the
front door writes into its own rc, and the user's `try-import` comes after everything the repository states.

## Good

```
build:gate --keep_going
try-import %workspace%/user.bazelrc
```

## Bad

```
build --disk_cache=<a directory of one person's machine>
build --remote_executor=grpc://<one machine's address>:8980
```
