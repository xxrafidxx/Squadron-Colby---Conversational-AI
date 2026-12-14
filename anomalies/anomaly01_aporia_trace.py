"""Anomaly 01 - Aporia Trace (Squadron Colby, Group 06).

A 3-turn Socratic elenchus engine:
    turn 1  Premise         - anchor on a universal claim ("all X are Y", "X always Y", "no X is Y")
    turn 2  Counter-Example - retrieve a case that contradicts the universal claim
    turn 3  Aporia          - state the contradiction and leave the interlocutor in productive doubt

The universal claim is detected with an explicit regex rule (UNIVERSAL_RULE), so the
trace is deterministic and auditable. Run:  python anomaly01_aporia_trace.py
"""
import re

# Regex rule: universal quantifier claims. Groups: subject, predicate.
UNIVERSAL_RULE = re.compile(
    r"^\s*(?:(?:all|every|each)\s+(?P<s1>[\w\s-]+?)\s+(?:are|is|can|have|has)\s+(?P<p1>[\w\s-]+?)"
    r"|(?P<s2>[\w\s-]+?)\s+(?:always|never)\s+(?P<p2>[\w\s-]+?)"
    r"|no\s+(?P<s3>[\w\s-]+?)\s+(?:is|are|can)\s+(?P<p3>[\w\s-]+?))\s*[.!]?\s*$",
    re.IGNORECASE,
)

# Small knowledge base of counter-examples: (subject keyword, predicate keyword) -> case
COUNTER_EXAMPLES = {
    ("bird", "fly"): "Penguins are birds, yet penguins cannot fly.",
    ("language model", "truth"): "A language model asked for a fake citation will fluently produce a false one.",
    ("swan", "white"): "Black swans (Cygnus atratus) live in Australia.",
    ("mammal", "birth"): "The platypus is a mammal that lays eggs.",
    ("courage", "endurance"): "Enduring in a foolish fight is endurance, yet we would not call it courage.",
}


def define(claim: str):
    """Turn 1 - Premise: parse the universal claim with the regex rule."""
    m = UNIVERSAL_RULE.match(claim)
    if not m:
        return None
    subj = (m.group("s1") or m.group("s2") or m.group("s3")).strip().lower()
    pred = (m.group("p1") or m.group("p2") or m.group("p3")).strip().lower()
    return {"subject": subj, "predicate": pred, "claim": claim.strip()}


def find_counter_example(premise):
    """Turn 2 - Counter-Example: a case that contradicts the universal premise."""
    for (s, p), case in COUNTER_EXAMPLES.items():
        if s in premise["subject"] and p in premise["predicate"]:
            return case
    return None


def socratic_trace(claim: str):
    """Run the full 3-turn elenchus. Returns a list of turns (the transcript)."""
    premise = define(claim)
    if premise is None:
        return [{"turn": 1, "stage": "Premise", "text": f"'{claim}' is not a universal claim; no elenchus needed."}]
    transcript = [{
        "turn": 1, "stage": "Premise",
        "text": f"You say: '{premise['claim']}'. So, without a single exception, every case of '{premise['subject']}' satisfies '{premise['predicate']}'?",
    }]
    case = find_counter_example(premise)
    if case is None:
        transcript.append({"turn": 2, "stage": "Counter-Example",
                           "text": "I can find no counter-example; the premise survives this round."})
        return transcript
    transcript.append({"turn": 2, "stage": "Counter-Example",
                       "text": f"But consider: {case} Does this case not fall under '{premise['subject']}'?"})
    transcript.append({"turn": 3, "stage": "Aporia",
                       "text": (f"Then your universal claim and this case contradict each other: both cannot be true. "
                                f"Either the case is not really '{premise['subject']}', or the claim must be narrowed. "
                                f"So what do we actually mean by '{premise['subject']}'? I confess I do not know either.")})
    return transcript


if __name__ == "__main__":
    claims = [
        "All birds can fly.",
        "Language models always tell the truth.",
        "Every swan is white.",
        "The ship is docked.",          # not universal -> no elenchus
    ]
    reached = 0
    for c in claims:
        print(f"\n=== {c}")
        t = socratic_trace(c)
        for turn in t:
            print(f"  [turn {turn['turn']} | {turn['stage']}] {turn['text']}")
        if t[-1]["stage"] == "Aporia":
            assert [x["stage"] for x in t] == ["Premise", "Counter-Example", "Aporia"]
            reached += 1
    assert reached == 3
    print(f"\nRESULT: {reached}/3 universal claims driven to aporia in exactly 3 turns; "
          f"non-universal claim correctly skipped by the regex rule.")
