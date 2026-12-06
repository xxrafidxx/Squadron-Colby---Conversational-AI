"""
USSE Noosphere — Mission 09 (SEC-09-LMC: Large Magellanic Cloud / Tarantula Nebula)
Station Role 3: Data & Payload Specialist
Deliverable: torchtpu_hbm_indexer.py
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import torch
import torch.nn.functional as F

from adaptive_rag_tpu_router import get_compute_device


@dataclass
class EpistemicClaim:
    doc_id: str
    entity: str
    attribute: str
    value: str
    timestamp_year: int
    authority_tier: float  # in [0.0, 1.0], e.g. 1.0 = Primary Observatory Telemetry, 0.4 = Legacy Archive


@dataclass
class ContradictionResolution:
    entity: str
    attribute: str
    winning_doc_id: str
    winning_value: str
    winning_weight: float
    superseded_claims: List[Tuple[str, str, int]]
    audit_explanation: str


def colbert_maxsim_bfloat16(query_Interaction,doc_Interaction,query_mask=None,doc_mask=None):
    q,d=query_Interaction,doc_Interaction
    if q.ndim!=3 or d.ndim!=3 or q.shape[0]!=d.shape[0] or q.shape[2]!=d.shape[2] or d.shape[1]==0:
        raise ValueError('Expected matching [B,Q,D], [B,L,D] tensors')
    if not torch.isfinite(q).all() or not torch.isfinite(d).all(): raise ValueError('Non-finite embedding')
    qm=torch.ones(q.shape[:2],dtype=torch.bool,device=q.device) if query_mask is None else query_mask.to(q.device)
    dm=torch.ones(d.shape[:2],dtype=torch.bool,device=d.device) if doc_mask is None else doc_mask.to(d.device)
    if qm.shape!=q.shape[:2] or dm.shape!=d.shape[:2] or qm.dtype!=torch.bool or dm.dtype!=torch.bool:
        raise ValueError('Invalid boolean padding mask')
    if not dm.any(dim=1).all(): raise ValueError('Document has no valid tokens')
    q=F.normalize(q.float(),dim=-1).to(torch.bfloat16)
    d=F.normalize(d.float(),dim=-1).to(torch.bfloat16)
    similarity=torch.einsum('bid,bjd->bij',q,d).float()
    similarity=similarity.masked_fill(~dm[:,None,:],float('-inf'))
    return similarity.max(dim=-1).values.masked_fill(~qm,0).sum(dim=-1)


class TorchTpuHbmIndexer:
    """
    Hardware-accelerated bfloat16 Late-Interaction Indexer & Epistemic Contradiction Resolver.
    Supports optional torch.compile(backend='tpu') when running on Google Cloud TPU / Colab TPU v5e-1.
    """

    def __init__(self, use_torch_compile: bool = False):
        self.device = get_compute_device()
        self.scorer_fn = colbert_maxsim_bfloat16
        if use_torch_compile and self.device.type == "tpu":
            self.scorer_fn = torch.compile(colbert_maxsim_bfloat16, backend="tpu")

    def rank_documents_maxsim(self,query_emb,doc_embs,doc_ids,doc_mask=None,query_mask=None):
        if query_emb.ndim==2: query_emb=query_emb.unsqueeze(0)
        if doc_embs.ndim!=3 or len(doc_ids)!=doc_embs.shape[0] or len(set(doc_ids))!=len(doc_ids): raise ValueError('Invalid document IDs/shape')
        if not doc_ids: return []
        n=len(doc_ids)
        if query_mask is not None:
            if query_mask.ndim==1: query_mask=query_mask.unsqueeze(0)
            query_mask=query_mask.expand(n,-1).to(self.device)
        q=query_emb.expand(n,-1,-1).to(self.device)
        d=doc_embs.to(self.device)
        with torch.no_grad():
            scores=self.scorer_fn(q,d,query_mask,None if doc_mask is None else doc_mask.to(self.device)).cpu().tolist()
        return sorted(zip(doc_ids,map(float,scores)),key=lambda x:x[1],reverse=True)

    def index_documents(self, embeddings, doc_ids, padding_mask=None):
        if embeddings.ndim != 3 or len(doc_ids) != embeddings.shape[0]:
            raise ValueError('Document IDs must match embeddings')
        self.document_embeddings = F.normalize(embeddings.float(),dim=-1).to(self.device,dtype=torch.bfloat16)
        self.document_ids = list(doc_ids)
        self.document_mask = None if padding_mask is None else padding_mask.to(self.device)

    def compute_maxsim(self, query_embeddings, query_mask=None):
        return self.rank_documents_maxsim(query_embeddings,self.document_embeddings,
                                         self.document_ids,self.document_mask,query_mask)

    def resolve_contradictions(
        self,
        claims: List[EpistemicClaim],
        current_year: int = 2026,
        alpha: float = 0.55,
        decay_lambda: float = 0.04,
    ) -> ContradictionResolution:
        """
        Resolves conflicting multi-hop claims about the same (entity, attribute) using
        Epistemic Authority Tier and Temporal Recency decay.
        """
        if not claims:
            raise ValueError("Claims list cannot be empty")

        if not 0 <= alpha <= 1 or not math.isfinite(decay_lambda) or decay_lambda < 0: raise ValueError("Invalid weighting")
        if len({(c.entity,c.attribute) for c in claims})!=1: raise ValueError("Mixed claim targets")
        if any(not math.isfinite(c.authority_tier) or not 0 <= c.authority_tier <= 1 or c.timestamp_year > current_year for c in claims): raise ValueError("Invalid authority/year")
        scored_claims: List[Tuple[float, EpistemicClaim]] = []
        for c in claims:
            age = max(0, current_year - c.timestamp_year)
            recency_factor = math.exp(-decay_lambda * age)
            weight = alpha * c.authority_tier + (1.0 - alpha) * recency_factor
            scored_claims.append((weight, c))

        scored_claims.sort(key=lambda x: x[0], reverse=True)
        best_weight, winner = scored_claims[0]
        superseded = [
            (c.doc_id, c.value, c.timestamp_year) for _, c in scored_claims[1:]
        ]

        explanation = (
            f"Resolved '{winner.entity}.{winner.attribute}' in favor of [{winner.doc_id}] "
            f"({winner.timestamp_year}, weight={best_weight}): '{winner.value}'. "
            f"Superseded {len(superseded)} older/lower-authority claim(s)."
        )
        return ContradictionResolution(
            entity=winner.entity,
            attribute=winner.attribute,
            winning_doc_id=winner.doc_id,
            winning_value=winner.value,
            winning_weight=best_weight,
            superseded_claims=superseded,
            audit_explanation=explanation,
        )


if __name__ == "__main__":
    torch.manual_seed(42)
    indexer = TorchTpuHbmIndexer(use_torch_compile=False)
    print(f"[Data Specialist] Running bfloat16 ColBERT MaxSim on device: {indexer.device}")

    q_vec = torch.randn(1, 8, 64)
    # Create 3 docs where doc_1 is strongly aligned with q_vec
    d0 = torch.randn(8, 64)
    d1 = q_vec.squeeze(0) + 0.05 * torch.randn(8, 64)
    d2 = torch.randn(8, 64)
    docs_tensor = torch.stack([d0, d1, d2], dim=0)

    ranked = indexer.rank_documents_maxsim(q_vec, docs_tensor, ["DOC_NOISE_0", "DOC_R136_TELEMETRY", "DOC_NOISE_2"])
    print("MaxSim Ranking:", ranked)
    assert ranked[0][0] == "DOC_R136_TELEMETRY"

    # Test SN 1987A vs Sanduleak -69 202 contradiction resolution
    conflicting_claims = [
        EpistemicClaim(
            doc_id="EARTH_CATALOG_1978",
            entity="Sanduleak -69 202",
            attribute="stellar_state",
            value="Intact Luminous Blue Supergiant (LMC)",
            timestamp_year=1978,
            authority_tier=0.60,
        ),
        EpistemicClaim(
            doc_id="NOOSPHERE_LMC_TELEMETRY_2026",
            entity="Sanduleak -69 202",
            attribute="stellar_state",
            value="Collapsed Core-Collapse Supernova Remnant SN 1987A with Equatorial Ring",
            timestamp_year=2026,
            authority_tier=0.98,
        ),
    ]
    res = indexer.resolve_contradictions(conflicting_claims)
    print("[Contradiction Resolver]", res.audit_explanation)
    assert res.winning_doc_id == "NOOSPHERE_LMC_TELEMETRY_2026"
    print("[PASS] Part 3 TorchTPU bfloat16 MaxSim Indexer & Contradiction Resolver verified!")
