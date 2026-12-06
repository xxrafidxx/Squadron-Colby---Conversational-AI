# Mission 09 deliverables

The [completed report](mission-09-doc.md) contains the roster, architecture, four station reports, captured verification output and reflection. The [PDF](mission-09-doc.pdf) is the main Moodle submission.

| Part | Source |
| --- | --- |
| 1 - Router | [adaptive_rag_tpu_router.py](adaptive_rag_tpu_router.py) |
| 2 - CRAG/Self-RAG | [crag_selfrag_protocol.py](crag_selfrag_protocol.py) |
| 3 - MaxSim and conflicts | [torchtpu_hbm_indexer.py](torchtpu_hbm_indexer.py) |
| 4 - Security | [route_hijack_sentinel.py](route_hijack_sentinel.py) |

[Verification log](evidence/verification.txt) | [Results](evidence/results.json) | [Team](00_Team_Roles.md) | [Compliance](06_AI_Act_Compliance.md)

Run python verify.py in an environment with PyTorch installed. Four course harnesses and 15 regression tests pass. No notebook is required by the brief.
