# Squadron Colby - Team and roles

Mission 10 | The Void Mirror, Semantic Entropy & The Dual-Defense Shield Wall | 13 December 2026

Assignments follow prior submissions. Automated verification records software test results, not individual signatures.

## Station assignments

| Station | Team member | Deliverable | Verification |
| --- | --- | --- | --- |
| Systems Architect | Rafid Mohammad Ahsan | telemetry_trace_architect.py | Automated PASS |
| Protocol Officer | Rafid Mohammad Ahsan | dual_defense_injection_protocol.py | Automated PASS |
| Data Specialist | Tahjib Al Sakin | semantic_entropy_estimator.py | Automated PASS |
| Security Sentinel | Kunal Choudhary | redteam_privilege_sentinel.py | Automated PASS |
| AI Security Officer | Mubina Rahaman Jerin | 06_AI_Act_Compliance.md | Controls documented |

## Who did what

| Team member | Work |
| --- | --- |
| Rafid Mohammad Ahsan | *Architect:* OpenTelemetry `gen_ai.*` span tree with `start_span`/`end_span`, OTLP/JSON export and the step/token/loop circuit breaker; showed that an alternating loop is stopped by the step ceiling, not the identity rule. Integrated pipeline (`run_experiments.py`). *Protocol:* Dual-LLM planner that sees only opaque variables, CaMeL interpreter with taint propagation and default-deny; 0 of 240 plans changed with buoy text, 0 restricted calls with untrusted arguments executed. |
| Tahjib Al Sakin | Semantic entropy with bidirectional entailment clustering and abstention at 0.85 nats; fixed the "void" negation bug; measured SE vs naive entropy and the limits of the heuristic entailment check (62 % on 16 labelled pairs, 0/4 consistent confabulations caught). |
| Kunal Choudhary | OWASP LLM01:2025 scanner with Unicode normalisation and nested base64 decoding, ASR benchmark, false-positive check and station RBAC; DEV suite ASR 0 %, HELD-OUT suite ASR 100 %, 0/16 benign requests blocked. |
| Mubina Rahaman Jerin | Safety and compliance review: evidence and limits of each control under EU AI Act Art. 12, 14 and 15. |

## Shared delivery

All four course harnesses, 18 regression tests and the experiments pass (`python verify.py`). Code and report preparation were AI-assisted. Review the shared code and your assigned section before submission.

Moodle (3 files): mission-10-doc.pdf · 00_Team_Roles.pdf · 06_AI_Act_Compliance.pdf

[Squadron repository - Mission 10](https://github.com/xxrafidxx/Squadron-Colby---Conversational-AI/tree/main/mission-10)
