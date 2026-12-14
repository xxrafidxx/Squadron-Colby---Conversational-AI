# Mission 10 deliverables

The [completed report](mission-10-doc.md) contains the roster, architecture, four station reports, the integrated pipeline, captured verification output and the reflection. The [PDF](mission-10-doc.pdf) is the main Moodle submission.

| Part | Source |
| --- | --- |
| 1 - OpenTelemetry tracer and circuit breaker | [telemetry_trace_architect.py](telemetry_trace_architect.py) |
| 2 - Dual-LLM and CaMeL | [dual_defense_injection_protocol.py](dual_defense_injection_protocol.py) |
| 3 - Semantic entropy | [semantic_entropy_estimator.py](semantic_entropy_estimator.py) |
| 4 - Red-team scanner and RBAC | [redteam_privilege_sentinel.py](redteam_privilege_sentinel.py) |

[Verification log](evidence/verification.txt) | [Results](evidence/results.json) | [OTLP trace](evidence/otlp_trace_S3.json) | [Team](00_Team_Roles.md) | [Compliance](06_AI_Act_Compliance.md)

Run `python verify.py` (Python 3.11+, standard library only). Four course harnesses and 18 regression tests pass.
