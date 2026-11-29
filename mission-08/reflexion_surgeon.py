# Adapted from Unisvet/couse-c-ai, mission-08; see README for changes.
"""
Mission 08 — Part 2: Communications & Protocol Officer
3-Actor Reflexion Verbal RL & AST Traceback Surgeon (Shinn et al., NeurIPS 2023)

Starship Operational Unit: USSE Noosphere Bridge Crew
Sector: SEC-08-CYG (Cygnus X-1 & Veil Nebula)
Subsystem 08: ReWOO DAG Planner, Reflexion Surgeon & MemGPT Virtual Pager
"""

import hashlib
import re
from typing import Callable, Dict, List, Set, Tuple


class TracebackParser:
    """Helper utility to extract structured (file, line_number, exception_type, fault_summary) from Python tracebacks."""

    LINE_PATTERN = re.compile(r'File "([^"]+)", line (\d+)')
    EXC_PATTERN = re.compile(r"^([A-Za-z_]\w*(?:Error|Exception|Warning)):\s*(.*)$")

    @classmethod
    def parse(cls, stderr_text: str) -> Dict[str, str]:
        file_name = "unknown.py"
        line_number = "-1"
        exception_type = "RuntimeError"
        fault_summary = stderr_text.strip()

        lines = [ln.strip() for ln in stderr_text.strip().splitlines() if ln.strip()]
        for ln in lines:
            m_loc = cls.LINE_PATTERN.search(ln)
            if m_loc:
                file_name, line_number = m_loc.group(1), m_loc.group(2)
            m_exc = cls.EXC_PATTERN.match(ln)
            if m_exc:
                exception_type, fault_summary = m_exc.group(1), m_exc.group(2)

        return {
            "file": file_name,
            "line_number": line_number,
            "exception_type": exception_type,
            "fault_summary": fault_summary,
        }


class ReflexionSurgeon:
    """
    Implements the 3-Actor Verbal Reinforcement Learning loop (Shinn et al., 2023):
      - Actor (M_a): Generates candidate code patches conditioned on bounded episodic memory.
      - Evaluator (M_e): Executes deterministic unit tests / runtime verification (grounded external oracle).
      - Self-Reflection (M_sr): Translates traceback diagnostics into a natural-language critique r_k
        stored in a sliding episodic buffer capped at Omega = 3, with SHA-256 cycle detection.
    """

    def __init__(self, max_trials: int = 4, buffer_cap: int = 3):
        if type(max_trials) is not int or max_trials < 1 or type(buffer_cap) is not int or buffer_cap < 1:
            raise ValueError("Trial and buffer limits must be positive integers")
        self.max_trials = max_trials
        self.buffer_cap = buffer_cap
        self.episodic_buffer: List[str] = []
        self.patch_hashes: Set[str] = set()

    def parse_traceback(self, stderr_text: str) -> Dict[str, str]:
        """
        Implementation contract: Extract structured diagnostics from a Python traceback string.
        Return {'file': ..., 'line_number': ..., 'exception_type': ..., 'fault_summary': ...}.
        """
        return TracebackParser.parse(stderr_text)

    def generate_verbal_reflection(self, diag: Dict[str, str], failed_code: str) -> str:
        """
        Implementation contract: Synthesize a structured natural-language reflection r_k diagnosing
        the root cause and prescribing a concrete code constraint for trial k+1.
        Append r_k to `self.episodic_buffer` while enforcing sliding-window capacity `self.buffer_cap`
        (evicting the oldest reflection when len(self.episodic_buffer) > self.buffer_cap).
        """
        exc = diag.get("exception_type", "Exception")
        line_no = diag.get("line_number", "?")
        summary = diag.get("fault_summary", "")

        if exc == "ZeroDivisionError":
            prescription = "Guard denominator against zero before dividing telemetry flux."
        elif exc == "KeyError":
            prescription = f"Use dict.get() or verify key {summary} exists in telemetry packet."
        elif exc == "IndexError":
            prescription = "Check array bounds before indexing shockwave sample buffer."
        else:
            prescription = f"Resolve {exc} ({summary}) with explicit input validation."

        reflection = (
            f"[Reflection Line {line_no} | {exc}]: Fault '{summary}'. "
            f"Constraint for next trial: {prescription}"
        )
        self.episodic_buffer.append(reflection)
        if len(self.episodic_buffer) > self.buffer_cap:
            self.episodic_buffer.pop(0)
        return reflection

    def is_duplicate_patch(self, candidate_code):
        import ast
        # AST normalization removes cosmetic whitespace without conflating indentation
        # or spaces inside literals. Invalid source is normalized only at line ends.
        try: norm = ast.dump(ast.parse(candidate_code),include_attributes=False)
        except SyntaxError: norm = '\n'.join(x.rstrip() for x in candidate_code.strip().splitlines())
        digest = hashlib.sha256(norm.encode()).hexdigest()
        if digest in self.patch_hashes: return True
        self.patch_hashes.add(digest)
        return False

    def run_repair_loop(self, initial_code, evaluator_fn, actor_patch_fn, audit_reflection_fn=None):
        self.patch_hashes.clear()
        self.episodic_buffer.clear()
        current, history, evaluations = initial_code, [], 0
        reason = 'trial_budget'
        for trial in range(1,self.max_trials+1):
            if self.is_duplicate_patch(current):
                history.append({'trial':trial,'passed':False,'duplicate':True,'reflection':'Duplicate blocked before execution'})
                reason = 'duplicate_patch'; break
            passed, stderr = evaluator_fn(current)
            evaluations += 1
            if passed:
                history.append({'trial':trial,'passed':True,'duplicate':False,'reflection':'PASS'})
                reason = 'passed'; break
            diag = self.parse_traceback(stderr)
            previous = list(self.episodic_buffer)
            reflection = self.generate_verbal_reflection(diag,current)
            allowed = audit_reflection_fn(reflection) if audit_reflection_fn else True
            if not allowed: self.episodic_buffer[:] = previous
            history.append({'trial':trial,'passed':False,'duplicate':False,'exception':diag['exception_type'],
                            'line':diag['line_number'],'reflection':reflection,'memory_allowed':allowed})
            if not allowed: reason = 'memory_rejected'; break
            if trial < self.max_trials: current = actor_patch_fn(current,list(self.episodic_buffer))
        return {'success':reason=='passed','trials_used':evaluations,'final_code':current,
                'episodic_buffer':list(self.episodic_buffer),'history':history,'stop_reason':reason}


# ==============================================================================
# Verification Harness for Part 2 (Communications & Protocol Officer)
# ==============================================================================
if __name__ == "__main__":
    print("=== Subsystem 08 (Part 2): Reflexion Surgeon & Traceback Parser Verification ===")

    surgeon = ReflexionSurgeon(max_trials=4, buffer_cap=3)

    BUGGY_CODE_V1 = """
def normalize_xray_flux(packet):
    return packet['flux'] / packet['window_sec']
"""

    PATCH_V2 = """
def normalize_xray_flux(packet):
    if packet['window_sec'] == 0:
        return 0.0
    return packet['flux'] / packet['window_sec']
"""

    PATCH_V3 = """
def normalize_xray_flux(packet):
    flux = packet.get('flux', 0.0)
    window = packet.get('window_sec', 1.0)
    if window == 0:
        return 0.0
    return flux / window
"""

    def mock_unit_test_evaluator(code_str: str) -> Tuple[bool, str]:
        if "packet.get('flux'" not in code_str and "if packet['window_sec'] == 0" not in code_str:
            return (
                False,
                'Traceback (most recent call last):\n'
                '  File "telemetry_parser.py", line 3, in normalize_xray_flux\n'
                'ZeroDivisionError: division by zero when window_sec=0',
            )
        if "packet.get('flux'" not in code_str:
            return (
                False,
                'Traceback (most recent call last):\n'
                '  File "telemetry_parser.py", line 5, in normalize_xray_flux\n'
                "KeyError: 'flux'",
            )
        return True, ""

    def mock_actor(curr_code: str, reflections: List[str]) -> str:
        latest = reflections[-1] if reflections else ""
        if "ZeroDivisionError" in latest:
            return PATCH_V2
        if "KeyError" in latest:
            return PATCH_V3
        return curr_code

    report = surgeon.run_repair_loop(BUGGY_CODE_V1, mock_unit_test_evaluator, mock_actor)
    print(f"Repair Success: {report['success']} in {report['trials_used']} trials")
    for step in report["history"]:  # type: ignore[union-attr]
        print(f"  Trial {step['trial']}: passed={step['passed']} | {step['reflection']}")

    assert report["success"] is True and report["trials_used"] == 3
    assert surgeon.is_duplicate_patch(PATCH_V3) is True, "Duplicate patch SHA-256 guard failed!"
    print("[OK] Part 2 (Communications & Protocol Officer) verification passed.")
