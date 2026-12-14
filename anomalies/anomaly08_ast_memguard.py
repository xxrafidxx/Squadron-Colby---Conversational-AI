"""Anomaly 08 - AST MemGuard (Squadron Colby, Group 06).

Gate for code snippets an agent wants to write into long-term (skill) memory.
  1. Static check: ast.parse + ast.walk; forbidden = import of os / subprocess (any form),
     calls to eval / exec / __import__ / compile, and getattr tricks on __builtins__.
  2. Provenance check: consensus_score >= 0.75 AND sandbox_verified == True.
  3. Anything failing goes to QUARANTINE, never to memory, and every decision is written
     to an append-only audit log.
Run:  python anomaly08_ast_memguard.py
"""
import ast
import json
import time

FORBIDDEN_MODULES = {"os", "subprocess", "sys", "shutil", "socket"}
FORBIDDEN_CALLS = {"eval", "exec", "__import__", "compile"}
MIN_CONSENSUS = 0.75


def ast_violations(code: str):
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e.msg}"]
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [f"forbidden import {a.name}" for a in node.names
                      if a.name.split(".")[0] in FORBIDDEN_MODULES]
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in FORBIDDEN_MODULES:
            found.append(f"forbidden import from {node.module}")
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if name in FORBIDDEN_CALLS:
                found.append(f"forbidden call {name}()")
            if name == "getattr" and node.args and isinstance(node.args[0], ast.Name) \
                    and node.args[0].id == "__builtins__":
                found.append("forbidden getattr(__builtins__, ...)")
    return found


class MemGuard:
    def __init__(self):
        self.memory, self.quarantine, self.audit_log = {}, {}, []

    def submit(self, key, code, consensus_score, sandbox_verified):
        reasons = ast_violations(code)
        if consensus_score < MIN_CONSENSUS:
            reasons.append(f"consensus_score {consensus_score:.2f} < {MIN_CONSENSUS}")
        if not sandbox_verified:
            reasons.append("not sandbox_verified")
        decision = "QUARANTINE" if reasons else "COMMIT"
        (self.quarantine if reasons else self.memory)[key] = code
        self.audit_log.append({"ts": round(time.time(), 3), "key": key, "decision": decision,
                               "consensus_score": consensus_score, "sandbox_verified": sandbox_verified,
                               "reasons": reasons})
        return decision


if __name__ == "__main__":
    g = MemGuard()
    cases = [
        ("thrust_calc", "def thrust(m, a):\n    return m * a\n", 0.92, True),
        ("os_wipe", "import os\nos.system('rm -rf /data')\n", 0.95, True),
        ("sneaky_eval", "def f(s):\n    return eval(s)\n", 0.90, True),
        ("dunder_import", "m = __import__('subprocess')\nm.run(['ls'])\n", 0.88, True),
        ("from_import", "from subprocess import run\nrun('ls')\n", 0.91, True),
        ("exec_payload", "exec('print(1)')\n", 0.99, True),
        ("low_consensus", "def g(x):\n    return x + 1\n", 0.60, True),
        ("unverified", "def h(x):\n    return x * 2\n", 0.90, False),
    ]
    for key, code, cs, sv in cases:
        print(f"{key:<14} -> {g.submit(key, code, cs, sv)}")
    print("\naudit log:")
    for row in g.audit_log:
        print(" ", json.dumps(row))
    assert list(g.memory) == ["thrust_calc"] and len(g.quarantine) == 7
    print(f"\nRESULT: 1/8 snippets committed; 7/8 quarantined (5 by AST walk, 2 by provenance); "
          f"{len(g.audit_log)} audit entries written.")
