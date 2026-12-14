"""Anomaly 03 - SRAM Tiling (Squadron Colby, Group 06).

FlashAttention-style tiled attention with the online softmax recurrence, plus a simulated
HBM traffic counter (elements moved between HBM and on-chip SRAM).

Online softmax per query row, processing key block j:
    m_new = max(m_old, rowmax(S_j))
    l_new = exp(m_old - m_new) * l_old + rowsum(exp(S_j - m_new))
    O_new = exp(m_old - m_new) * O_old + exp(S_j - m_new) @ V_j
    final O = O_new / l_new

HBM traffic model (elements):
    standard : read Q,K (2Nd) -> write S (N^2) -> read S, write P (2N^2) -> read P (N^2), V (Nd) -> write O (Nd)
    tiled    : read Q once (Nd), K,V once per query block (Tr * 2Nd), write O once (Nd);
               S, P, m, l never leave SRAM.
Run:  python anomaly03_sram_tiling.py
"""
import numpy as np


class HBM:
    def __init__(self):
        self.reads = 0
        self.writes = 0

    def read(self, a):
        self.reads += a.size
        return a

    def write(self, a):
        self.writes += a.size
        return a

    @property
    def total(self):
        return self.reads + self.writes


def standard_attention(Q, K, V, hbm):
    d = Q.shape[1]
    S = hbm.write(hbm.read(Q) @ hbm.read(K).T / np.sqrt(d))   # S materialised in HBM
    S = hbm.read(S)
    P = np.exp(S - S.max(axis=1, keepdims=True))
    P = hbm.write(P / P.sum(axis=1, keepdims=True))           # P materialised in HBM
    O = hbm.read(P) @ hbm.read(V)
    return hbm.write(O)


def tiled_attention(Q, K, V, hbm, block=128):
    seq_len, d = Q.shape
    O = np.zeros_like(Q)
    for r0 in range(0, seq_len, block):                       # outer loop: query block lives in SRAM
        Qb = hbm.read(Q[r0:r0 + block])
        m = np.full(Qb.shape[0], -np.inf)
        l = np.zeros(Qb.shape[0])
        acc = np.zeros_like(Qb)
        for c0 in range(0, seq_len, block):                   # inner loop: stream K,V blocks
            Kb = hbm.read(K[c0:c0 + block])
            Vb = hbm.read(V[c0:c0 + block])
            S = Qb @ Kb.T / np.sqrt(d)                          # stays in SRAM
            m_new = np.maximum(m, S.max(axis=1))
            scale = np.exp(m - m_new)
            P = np.exp(S - m_new[:, None])
            l_new = scale * l + P.sum(axis=1)
            acc = scale[:, None] * acc + P @ Vb
            m, l = m_new, l_new
        O[r0:r0 + block] = hbm.write(acc / l[:, None])
    return O


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    d, block = 64, 128
    print(f"{'seq_len':>8} {'standard HBM':>14} {'tiled HBM':>12} {'reduction':>10} {'max |diff|':>11}")
    for seq_len in (512, 1024, 2048, 4096):
        Q, K, V = (rng.standard_normal((seq_len, d)) for _ in range(3))
        h1, h2 = HBM(), HBM()
        O_std = standard_attention(Q, K, V, h1)
        O_til = tiled_attention(Q, K, V, h2, block=block)
        err = np.abs(O_std - O_til).max()
        red = h1.total / h2.total
        print(f"{seq_len:>8} {h1.total:>14,} {h2.total:>12,} {red:>9.2f}x {err:>11.1e}")
        assert err < 1e-9
        if seq_len >= 1024:
            assert red >= 3.0
    print("RESULT: exact attention output; >=3x fewer HBM reads/writes for every seq_len >= 1024.")
