"""Formatted pass/fail pytest summary script for report screenshots."""

from __future__ import annotations

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def main() -> int:
    xml_path = Path("/tmp/flytbase_pytest_report.xml")
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "backend/tests",
        "-v",
        f"--junitxml={xml_path}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)

    print("=" * 78)
    print(" FLYTBASE DRONE SECURITY ANALYST AGENT — TEST VERIFICATION REPORT")
    print("=" * 78)

    if not xml_path.exists():
        print(proc.stdout)
        print(proc.stderr)
        return proc.returncode

    tree = ET.parse(xml_path)
    root = tree.getroot()
    suite = root.find("testsuite")
    if suite is None:
        suite = root
    total = int(suite.attrib.get("tests", 0))
    failures = int(suite.attrib.get("failures", 0))
    errors = int(suite.attrib.get("errors", 0))
    skipped = int(suite.attrib.get("skipped", 0))
    elapsed = float(suite.attrib.get("time", 0.0))

    print(f"{'STATUS':<8} {'TEST MODULE':<30} {'CASE NAME'}")
    print("-" * 78)
    for tc in root.iter("testcase"):
        classname = tc.attrib.get("classname", "").split(".")[-1]
        name = tc.attrib.get("name", "")
        if tc.find("failure") is not None or tc.find("error") is not None:
            status = "FAIL"
        elif tc.find("skipped") is not None:
            status = "SKIP"
        else:
            status = "PASS"
        print(f"{status:<8} {classname:<30} {name}")

    passed = total - failures - errors - skipped
    print("-" * 78)
    print(
        f"SUMMARY: {passed}/{total} PASSED | {failures} FAILED | {errors} ERRORS | "
        f"{skipped} SKIPPED | {elapsed:.2f}s"
    )
    print("=" * 78)
    return 0 if (failures == 0 and errors == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
