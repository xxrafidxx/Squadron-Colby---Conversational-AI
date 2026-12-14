"""Run every anomaly bounty script and store its output in evidence/<name>.txt."""
import pathlib
import subprocess
import sys

here = pathlib.Path(__file__).parent
(here / "evidence").mkdir(exist_ok=True)
ok = True
for f in sorted([*here.glob("anomaly*.py"), here / "deadlock_byzantine_sentinel.py"]):
    r = subprocess.run([sys.executable, str(f)], capture_output=True, text=True)
    (here / "evidence" / f"{f.stem}.txt").write_text(r.stdout + r.stderr)
    last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    print(f"{'PASS' if r.returncode == 0 else 'FAIL'}  {f.name:<34} {last[:110]}")
    ok &= r.returncode == 0
sys.exit(0 if ok else 1)
