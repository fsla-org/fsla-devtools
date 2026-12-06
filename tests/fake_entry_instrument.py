"""A STUB INSTRUMENT OVER A TIMING ENTRY (tests/rules' `probe_entry`): the entry's description read at the path `$(entry)`
gave, its bundle and cells found at their runfiles paths in the tree, so the gate proves an instrument's tree holds an
entry's runfiles.
`fake_entry_instrument.py DESCRIPTION --json OUT`"""
import json
import sys
from pathlib import Path

entry = json.loads(Path(sys.argv[1]).read_text())
found = {"owner": entry["owner"], "bundle_manifest": Path(entry["bundle"]["manifest"]).is_file(),
         "cells": [Path(c).is_file() for c in entry["cells"]]}
if not found["bundle_manifest"] or not all(found["cells"]):
    raise SystemExit(f"the entry's runfiles are not in the tree: {found}")
Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(found, sort_keys=True) + "\n")
