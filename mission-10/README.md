# Mission 10 - The Void Mirror and the Dual-Defense Shield Wall

Squadron Colby | Conversational AI | Winter 2026/27

## Run

Python 3.11+ and the standard library only; tested with Python 3.13. No API key.

```sh
python verify.py        # 4 course harnesses, 18 regression tests, experiments; writes evidence/
python run_experiments.py
```

## Deliverables

[Completed report](mission-10-doc.md) | [Required Moodle PDF](mission-10-doc.pdf) | [Deliverables overview](Deliverables.md) | [Team roles](00_Team_Roles.md) | [Compliance](06_AI_Act_Compliance.md)

- telemetry_trace_architect.py: OpenTelemetry `gen_ai.*` spans, step/token/loop circuit breaker, OTLP/JSON export.
- dual_defense_injection_protocol.py: Quarantined and Privileged LLM roles, CaMeL taint policy, plan execution.
- semantic_entropy_estimator.py: bidirectional entailment clustering and semantic entropy with abstention.
- redteam_privilege_sentinel.py: OWASP LLM01:2025 scanner, ASR benchmark and station RBAC.
- run_experiments.py: labelled fixture sets per station and the integrated pipeline (136 end-to-end attack runs).
- test_mission10.py and verify.py: regression tests and the verification runner.
- evidence/: verification log, results, an OTLP trace and source hashes.

Results: the CaMeL layer let 0 of 136 attack runs reach a restricted actuator, although the pattern scanner missed all 12 held-out attacks. Semantic entropy separated the fixture confabulations but cannot catch a consistently repeated wrong answer. All texts and log-probabilities are fixtures, not LLM measurements.

Source: [professor's Mission 10 files](https://github.com/Unisvet/couse-c-ai/tree/02e6afdb8f92f6ad3c23227475953e68a223f479/mission-10). The four course `__main__` harnesses are unchanged; extensions are listed in the report. AI assistance is disclosed.

## Submit

Moodle: mission-10-doc.pdf, 00_Team_Roles.pdf and 06_AI_Act_Compliance.pdf. Course portal Week 10 / 4. Transmit Solution: https://github.com/xxrafidxx/Squadron-Colby---Conversational-AI/tree/main/mission-10
