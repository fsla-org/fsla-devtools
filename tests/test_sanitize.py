"""The sanitizer primitive (`fsla_devtools.sanitize`) reads a compute-sanitizer report whole, no GPU: a CUDA API-call error
(named by its error and its call) is told apart from a kernel error; a kernel error is refused; an API error passes only where
the kernel declares it; a report whose count the parse does not match is refused; a declared race idiom passes only when every
record is it. The reports are compute-sanitizer's own format."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fsla_devtools import sanitize

FRAMES = ("=========     Saved host backtrace up to driver entry point at error\n"
          "=========         Host Frame: main in python.c:15 [0x913d3b] in python3\n=========\n")
SAFE = ("cudaErrorNotSupported", "cudaDeviceGetAttribute")
PROBE = ('========= Program hit cudaErrorNotSupported (error 801) due to "operation not supported" '
         "on CUDA API call to cudaDeviceGetAttribute.\n" + FRAMES)
DRIVER = ('========= Program hit CUDA_ERROR_NOT_FOUND (error 500) due to "named symbol not found" '
          "on CUDA Driver API call to cuGetProcAddress_v2.\n" + FRAMES)
KERNEL = ("========= Invalid __global__ read of size 4 bytes\n=========     at produce_kernel+0x40 in produce.cu:200\n"
          "=========     by thread (0,0,0) in block (1,0,0)\n=========\n")
TAIL = ".  [100%]\n1 passed in 2.5s\n========= ERROR SUMMARY: {n} errors\n"


def report(*records: str) -> str:
    return "========= COMPUTE-SANITIZER\n" + "".join(records) + TAIL.format(n=len(records))


class Report(unittest.TestCase):
    def test_a_clean_report_passes_with_nothing_to_say(self):
        self.assertEqual(sanitize.judge(report()), (True, ""))

    def test_api_errors_are_named_and_refused_until_the_kernel_declares_them(self):
        ok, why = sanitize.judge(report(PROBE, DRIVER))
        self.assertFalse(ok)
        self.assertIn("2 API-call error(s)", why)
        self.assertIn("cudaErrorNotSupported on cudaDeviceGetAttribute", why)
        self.assertIn("CUDA_ERROR_NOT_FOUND on cuGetProcAddress_v2", why)
        self.assertNotIn("KERNEL", why)
        #: the whole report rides with a refusal: the headers, the backtraces
        self.assertIn("Host Frame: main", why)
        self.assertIn("COMPUTE-SANITIZER", why)

    def test_a_declared_api_error_passes_and_prints_its_reason(self):
        allowed = {SAFE: "a feature query that falls back"}
        ok, why = sanitize.judge(report(PROBE), allowed)
        self.assertTrue(ok)
        self.assertIn("cudaErrorNotSupported on cudaDeviceGetAttribute -- a feature query that falls back", why)
        #: the entry names ONE error on ONE call: the same call's other error is not admitted
        other = PROBE.replace("801", "1").replace("cudaErrorNotSupported", "cudaErrorInvalidValue")
        self.assertFalse(sanitize.judge(report(other), allowed)[0])

    def test_a_kernel_error_is_refused_even_beside_declared_api_errors(self):
        ok, why = sanitize.judge(report(PROBE, KERNEL), {SAFE: "a feature query that falls back"})
        self.assertFalse(ok)
        self.assertIn("1 KERNEL error(s)", why)
        self.assertIn("Invalid __global__ read", why)
        self.assertNotIn("API-call error(s)", why)

    def test_records_are_classified_by_form(self):
        diagnostic = "========= CUDA API Error: Kernel (k) cannot be found in library\n=========\n"
        records = sanitize.parse_report(report(PROBE, KERNEL, DRIVER, diagnostic))
        self.assertEqual([r.kind for r in records], ["api", "kernel", "api", "api"])
        self.assertEqual((records[0].error, records[0].call), ("cudaErrorNotSupported", "cudaDeviceGetAttribute"))
        self.assertEqual((records[2].error, records[2].call), ("CUDA_ERROR_NOT_FOUND", "cuGetProcAddress_v2"))

    def test_a_count_the_parse_does_not_match_is_refused(self):
        ok, why = sanitize.judge(report(PROBE).replace("ERROR SUMMARY: 1 errors", "ERROR SUMMARY: 3 errors"))
        self.assertFalse(ok)
        self.assertIn("UNPARSED", why)
        self.assertIn("3 errors, 1 records", why)


class Asserted(unittest.TestCase):
    RACE = ("========= Race reported between Write access at carry_kernel (void) in k.cu:{w}\n"
            "=========     and Read access at carry_kernel (void) in k.cu:{r}\n")

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        (self.root / "k.cu").write_text("a\nflag = 1;\nb\nx = flag;\n")
        declared = {"test": "t", "tool": "racecheck", "kernel": "carry_kernel", "source": "k.cu", "writes": ["flag = 1;"],
                    "reads": ["x = flag;"], "hazard_types": ["RAW"], "proof": "p", "exit_condition": "e"}
        self.decl = sanitize.exceptions_of({"asserted": [declared]}).asserted[("t", "racecheck")]

    def hazards(self, race: str) -> str:
        return race + "Potential RAW hazard\n========= RACECHECK SUMMARY: 1 hazards displayed (1 errors, 0 warnings)\n"

    def test_the_declared_idiom_passes_and_another_line_does_not(self):
        ok, _ = sanitize.adjudicate(self.decl, self.hazards(self.RACE.format(w=2, r=4)), self.root)
        self.assertTrue(ok)
        ok, why = sanitize.adjudicate(self.decl, self.hazards(self.RACE.format(w=1, r=4)), self.root)
        self.assertFalse(ok)
        self.assertIn("OUTSIDE the declared idiom", why)

    def test_an_expression_that_moved_is_refused(self):
        (self.root / "k.cu").write_text("flag = 1;\nflag = 1;\nx = flag;\n")
        with self.assertRaises(LookupError):
            sanitize.adjudicate(self.decl, self.hazards(self.RACE.format(w=1, r=3)), self.root)

    def test_a_declaration_is_dead_when_no_hazard_is_reported(self):
        ok, why = sanitize.adjudicate(self.decl, "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n", self.root)
        self.assertTrue(ok)
        self.assertIn("NOW DEAD", why)


class ToolOptions(unittest.TestCase):
    OPTIONS = {"synccheck": ["--num-cuda-barriers", "512"]}

    def line(self, tool: str, options: dict) -> list[str]:
        return sanitize.tool_command("/cs", "py", "t.py::a", tool, options)

    def test_a_tool_without_options_has_the_bare_command_line(self):
        self.assertEqual(self.line("memcheck", {}),
                         ["/cs", "--tool=memcheck", "--error-exitcode=1", "py", "-m", "pytest", "t.py::a", "-x", "-q"])

    def test_options_are_on_their_tools_line_alone_and_as_given(self):
        self.assertEqual(self.line("synccheck", self.OPTIONS),
                         ["/cs", "--tool=synccheck", "--error-exitcode=1", "--num-cuda-barriers", "512",
                          "py", "-m", "pytest", "t.py::a", "-x", "-q"])
        self.assertEqual(self.line("memcheck", self.OPTIONS), self.line("memcheck", {}))

    def test_a_tool_the_lane_does_not_run_is_refused(self):
        self.assertEqual(sanitize.tool_options_of(self.OPTIONS), self.OPTIONS)
        with self.assertRaisesRegex(ValueError, "does not run"):
            sanitize.tool_options_of({"valgrind": ["--x"]})
        with self.assertRaises(ValueError):
            sanitize.tool_options_of({"synccheck": "--num-cuda-barriers"})


class Toolkit(unittest.TestCase):
    def test_the_sanitizer_is_the_pins_by_path_and_by_version_text(self):
        root = Path(tempfile.mkdtemp())
        binary = root / "compute-sanitizer"
        binary.write_text("#!/bin/sh\necho 'NVIDIA  (R) Compute Sanitizer\nVersion 13.0.1'\n")
        binary.chmod(0o755)
        pin = root / "pin.json"
        pin.write_text(json.dumps({"version_texts": {"compute-sanitizer": "NVIDIA (R) Compute Sanitizer Version 13.0.1"}}))
        self.assertIsNone(sanitize.check_sanitizer(binary, pin))
        pin.write_text(json.dumps({"version_texts": {"compute-sanitizer": "another release"}}))
        self.assertIn("is not the toolkit pin's", sanitize.check_sanitizer(binary, pin))
        self.assertIn("an absolute path", sanitize.check_sanitizer(Path("compute-sanitizer"), pin))


if __name__ == "__main__":
    unittest.main()
