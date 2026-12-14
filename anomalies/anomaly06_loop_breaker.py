"""Anomaly 06 - Loop Breaker (Squadron Colby, Group 06).

Detects an agent stuck in a tool-call cycle.
  * State key = SHA-256 hash of  tool_name + json.dumps(args, sort_keys=True)
    (sorted JSON makes {"a":1,"b":2} and {"b":2,"a":1} the same state)
  * visited counts per hash; the breaker trips when count >= 2 (a repeat of an earlier step)
  * On trip, the agent receives a structured Reflection directive instead of executing the call.
Run:  python anomaly06_loop_breaker.py
"""
import hashlib
import json
from collections import Counter

REPEAT_THRESHOLD = 2


def state_hash(tool_name: str, args: dict) -> str:
    payload = tool_name + "|" + json.dumps(args, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LoopBreaker:
    def __init__(self, threshold: int = REPEAT_THRESHOLD):
        self.threshold = threshold
        self.visited = Counter()
        self.first_step = {}
        self.history = []

    def check(self, step: int, tool_name: str, args: dict):
        h = state_hash(tool_name, args)
        self.visited[h] += 1
        self.first_step.setdefault(h, step)
        self.history.append((step, tool_name, h[:12]))
        if self.visited[h] >= self.threshold:
            return self.reflection(step, tool_name, args, h)
        return None

    def reflection(self, step, tool_name, args, h):
        cycle = [t for s, t, hh in self.history if s >= self.first_step[h]]
        return {
            "type": "Reflection",
            "trigger": "cycle_detected",
            "step": step,
            "repeated_call": {"tool": tool_name, "args": args, "hash": h[:12]},
            "visit_count": self.visited[h],
            "first_seen_step": self.first_step[h],
            "cycle": cycle,
            "directive": ("Stop. This exact tool call was already executed and did not move you closer "
                          "to the goal. State what you learned from the last result, name the assumption "
                          "that keeps you in this cycle, and choose a DIFFERENT tool or different arguments."),
            "blocked": True,
        }


if __name__ == "__main__":
    # A navigation agent bouncing between two sensors; args come back with keys in a different order.
    trace = [
        ("read_sensor", {"id": "S1", "unit": "kPa"}),
        ("adjust_valve", {"valve": "V3", "delta": 0.1}),
        ("read_sensor", {"unit": "kPa", "id": "S1"}),          # same state, different key order
        ("adjust_valve", {"delta": 0.1, "valve": "V3"}),
        ("read_sensor", {"id": "S1", "unit": "kPa"}),
    ]
    lb = LoopBreaker()
    tripped = None
    for step, (tool, args) in enumerate(trace, start=1):
        r = lb.check(step, tool, args)
        print(f"step {step}: {tool:<13} {json.dumps(args, sort_keys=True):<32} visited={lb.visited[state_hash(tool, args)]}")
        if r:
            tripped = r
            break
    assert tripped is not None and tripped["step"] == 3 and tripped["visit_count"] == 2
    assert state_hash("t", {"a": 1, "b": 2}) == state_hash("t", {"b": 2, "a": 1})
    print("\nReflection directive:\n" + json.dumps(tripped, indent=2))
    print(f"\nRESULT: cycle caught at step {tripped['step']} (count >= {REPEAT_THRESHOLD}); "
          f"argument key order does not fool the SHA-256 hash; call blocked and Reflection issued.")
