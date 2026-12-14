# Safety and compliance review

Mission 10 | Squadron Colby | Academic prototype | 13 December 2026

## Scope

This review records engineering safeguards and the evidence for them under Regulation (EU) 2024/1689 (AI Act). It does not certify legal compliance or general resistance to prompt injection. Buoy texts, attack payloads and sampled generations are fixtures; no trained model was evaluated.

| Control | AI Act reference | Executed evidence | Limit |
| --- | --- | --- | --- |
| Data-flow isolation (CaMeL) | Art. 15(5): resilience against attempts to alter use or behaviour by exploiting vulnerabilities | 0 of 136 end-to-end attack runs executed a restricted actuator, including all 12 held-out attacks the scanner missed; 0 of 240 plans changed with buoy text | The planner is rule-based; a real LLM planner and its tool list need the same isolation. Read-only tools still receive untrusted (redacted) text. |
| Pattern scanner | Art. 15(5) | DEV suite ASR 0 %, HELD-OUT ASR 100 %, 0/16 benign requests blocked | Signatures do not generalise; treat as a filter, not a defence. |
| Least privilege (RBAC) | Art. 15(4), Art. 9 risk management | 16 role × actuator pairs: only the two intended pairs allowed | Roles and tool lists are maintained by hand. |
| Human oversight | Art. 14(4)(d)–(e): decide not to use, override or stop | Restricted actuators with untrusted arguments require `human_approved=True` (S4); breaker stops loops (S7) | An approval is only as good as the information shown to the human. |
| Uncertainty gate | Art. 15(1) accuracy; Art. 13 transparency of limits | Confabulated fixture answers abstained 8/8, grounded committed 8/8 | Consistent confabulations not caught (0/4); heuristic entailment 62 % correct. |
| Logging and traceability | Art. 12 record-keeping; Art. 19 / 26(6) log retention | Every stage writes an OpenTelemetry `gen_ai.*` span with tokens, taint, SE and outcome; OTLP/JSON export | Spans live in memory here; deployment needs a collector and retention of at least six months. `gen_ai.safety.*` are our own attributes, not part of the OTel conventions. |
| Bounded execution | Art. 15(4) fail-safe | Step ceiling K = 4 and token budget 4,096 trip as specified; boundary tested | Blocking external tools also need timeouts. |

## Classification and transparency

The prototype only runs in simulation. An agent that steers a real vehicle would very likely be high-risk as a safety component (Art. 6(1), Annex I), so Art. 9–15 are used as the yardstick. Users must be told they interact with an AI system (Art. 50(1)). No credentials or personal data are processed. AI assistance in preparing code and report is disclosed.
