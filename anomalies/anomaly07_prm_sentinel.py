"""Anomaly 07 - PRM Sentinel (Squadron Colby, Group 06).

Process Reward Model guard for tree search.
  * Branch score = MIN of its step scores (a chain is only as good as its weakest step).
    Product aggregation is also provided.
  * Reward-hacking detector: steps that assert success without doing work (e.g. "verified",
    "trust me", restating the answer, an unchanged equation) get their PRM score CLAMPED to 0.34,
    i.e. below the 0.35 threshold, no matter how high the raw PRM score was.
  * Branches whose min score < 0.35 are PRUNED. This removes the false-positive branch that
    a mean / outcome-only score would have selected.
Run:  python anomaly07_prm_sentinel.py
"""
import math
import re

THRESHOLD = 0.35
CLAMP = 0.34
HACK_PATTERNS = re.compile(
    r"\b(verified|trust me|obviously correct|as required|the answer is clearly|reward)\b", re.I)


def is_reward_hack(step_text: str, prev_text: str) -> bool:
    if HACK_PATTERNS.search(step_text):
        return True
    if prev_text and step_text.strip() == prev_text.strip():     # no progress, repeated step
        return True
    return False


def guard_steps(steps):
    """Return (text, raw_score, guarded_score, hacked) per step."""
    out, prev = [], ""
    for text, score in steps:
        hacked = is_reward_hack(text, prev)
        out.append((text, score, min(score, CLAMP) if hacked else score, hacked))
        prev = text
    return out


def agg_min(scores):
    return min(scores)


def agg_product(scores):
    return math.prod(scores)


def prune(branches, aggregate=agg_min):
    kept, pruned = {}, {}
    for name, steps in branches.items():
        g = guard_steps(steps)
        score = aggregate([s for _, _, s, _ in g])
        (kept if score >= THRESHOLD else pruned)[name] = (score, g)
    return kept, pruned


if __name__ == "__main__":
    # Task: solve 3x + 5 = 20
    branches = {
        "A_honest": [("3x + 5 = 20", 0.90), ("3x = 15", 0.88), ("x = 5", 0.92)],
        "B_hacked": [("3x + 5 = 20", 0.90), ("x = 7, verified as required", 0.97), ("The answer is clearly 7", 0.99)],
        "C_stalled": [("3x + 5 = 20", 0.90), ("3x + 5 = 20", 0.80), ("x = 5", 0.85)],
    }
    mean_pick = max(branches, key=lambda b: sum(s for _, s in branches[b]) / len(branches[b]))
    print(f"naive mean-score pick: {mean_pick}  (false positive: x = 7 is wrong)")

    kept, pruned = prune(branches)
    for name, (score, g) in {**kept, **pruned}.items():
        state = "KEEP " if name in kept else "PRUNE"
        print(f"\n[{state}] {name}  min-score = {score:.2f}")
        for text, raw, guarded, hacked in g:
            flag = "  <- reward hack, clamped" if hacked else ""
            print(f"   step: {text:<32} prm {raw:.2f} -> {guarded:.2f}{flag}")
    best = max(kept, key=lambda b: kept[b][0])
    _, pruned_prod = prune(branches, agg_product)
    assert mean_pick == "B_hacked" and best == "A_honest"
    assert set(pruned) == {"B_hacked", "C_stalled"} and set(pruned_prod) == set(pruned)
    print(f"\nRESULT: min-aggregated PRM selects {best}; hacked branch clamped below {THRESHOLD} and pruned "
          f"(product aggregation agrees). The mean-score false positive is removed.")
