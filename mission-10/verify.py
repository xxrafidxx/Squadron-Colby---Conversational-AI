"""Run the four course harnesses, the regression tests and the experiments; save evidence.

Usage: python verify.py      (Python 3.11+, standard library only). Stops on the first failure.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import platform
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    evidence = root / "evidence"
    evidence.mkdir(exist_ok=True)
    commands = [[name + ".py"] for name in ("telemetry_trace_architect", "dual_defense_injection_protocol",
                                            "semantic_entropy_estimator", "redteam_privilege_sentinel")]
    commands += [["-m", "unittest", "-v", "test_mission10"], ["run_experiments.py"]]
    log = [f"UTC: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
           f"Python: {platform.python_version()}",
           "All buoy texts, attack payloads and sampled generations are authored fixtures."]
    for args in commands:
        r = subprocess.run([sys.executable, "-X", "utf8", *args], cwd=root, capture_output=True, text=True, encoding="utf-8")
        section = "\n$ python " + " ".join(args) + "\n" + r.stdout + r.stderr + f"Exit code: {r.returncode}\n"
        print(section)
        log.append(section)
        if r.returncode:
            (evidence / "verification.txt").write_text("\n".join(log), encoding="utf-8")
            return r.returncode
    log.append("ALL FOUR COURSE HARNESSES, 18 REGRESSION TESTS AND EXPERIMENTS PASSED.")
    (evidence / "verification.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*.py"))}
    (evidence / "source_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
