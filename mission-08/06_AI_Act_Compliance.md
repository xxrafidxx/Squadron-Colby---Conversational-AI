# Safety and compliance review

Mission 08 | Squadron Colby | Academic simulation | 29 November 2026

## Scope and evidence

This is a coursework prototype using deterministic fixtures. This document records safety, integrity and transparency controls; it is not a legal certification or a finding that the implementation is suitable for operational use.

| Control | Observed evidence | Limit |
| --- | --- | --- |
| Bounded execution | Four-trial repair limit; repeated code blocked before re-execution; five-second fixture subprocess timeout. | Threaded tool callbacks still need their own external I/O timeouts. |
| Grounded repair | Real ZeroDivisionError and KeyError followed by four passing assertions on trial 3. | The fixture tests do not cover every input or guarantee convergence. |
| Code gate | Forbidden imports, dangerous names/calls and object-graph access rejected. Only exact authored fixtures execute. | AST denylisting and Python isolated mode are not an OS sandbox. |
| Memory integrity | Finite trust >= 0.75 and trusted local origin required; injected bypass instruction rejected. | Trust metadata must be authentic; signatures miss novel paraphrases. |
| Context accounting | 810 estimated tokens reduced to 410 by evicting two messages; core-only pressure remains explicit. | Word-count estimates and fixed embeddings are illustrative. Archive is not durable. |
| Reproducibility | Four passing harnesses, 16 tests, raw results and source hashes supplied. | Passing fixture tests do not establish general LLM accuracy or navigation safety. |

## Responsible preparation

Course starter code is attributed in the report and README. Code, tests and documents were prepared with Codex assistance. No fabricated API calls, model training, human signatures or spacecraft experiments are claimed. Team names carry forward the earlier roster. Test data contain synthetic telemetry and authored code fixtures; no credentials are required.

## Review before operational use

Use authenticated provenance and separate permissions for memory writes. Review the scope and expiry of retained advice, and preserve human override. Run arbitrary candidate code only in a genuinely isolated environment with restricted resources and capabilities. Validate retrieval and repair against representative workloads before making performance or safety claims.
