#!/usr/bin/env python3
"""Cairn: a protein multiple sequence alignment program.

Pipeline:
  1. guide tree: neighbor-joining on distances. For small families the
     distances come from fast banded-free global DP pairwise alignments
     (Kimura-corrected identity); otherwise from 3-mer cosine vectors.
  2. progressive alignment along the tree. Profile-profile DP optimizes a
     weighted sum-of-pairs score (Henikoff position-based sequence weights,
     BLOSUM62 residue scores) with affine gap costs whose open/extend
     penalties scale with the residue occupancy of the column the gap
     opposes, and with free terminal gaps.
  3. iterative refinement: every edge of the guide tree defines a
     bipartition; the two subalignments are re-aligned and the merge is
     kept iff the explicit sum-of-pairs objective improves. Passes repeat
     until no edge helps or a time budget expires.
"""
import math
import os
import random
import sys
import time

import numpy as np

T_START = time.time()

AA20 = "ARNDCQEGHILKMFPSTWYV"
XC = 20          # internal code: non-standard residue letter
GAPC = 21        # internal code: gap
NSTATE = 22

B62 = np.array([
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2],
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4],
], dtype=np.float64)

SM = np.full((21, 21), -1.0)
SM[:20, :20] = B62


def set_matrix(ms, mc):
    SM[:20, :20] = B62 * ms + mc
    SM[20, :] = -1.0
    SM[:, 20] = -1.0

GAP_CHARS = set("-.~+#")


# ---------------------------------------------------------------- params

def _fenv(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


GO = _fenv("CAIRN_GO", 10.0)
GE = _fenv("CAIRN_GE", 1.0)
BUDGET = _fenv("CAIRN_BUDGET", 300.0)     # refinement time budget, seconds
KMERMER = 3
PAIR_DIST_MAXN = int(_fenv("CAIRN_PAIRDISTN", 40))
PAIR_DIST_MAXL = int(_fenv("CAIRN_PAIRDISTL", 1100))
REFINE_PASSES = int(_fenv("CAIRN_PASSES", 8))
EXACT_OBJ_MAXN = int(_fenv("CAIRN_EXACTN", 48))
SEED = int(_fenv("CAIRN_SEED", 12345))
# terminal gap handling: 0 = free, 1 = extension-only, 2 = fully charged
LEAD = int(_fenv("CAIRN_LEAD", 1))
TAIL = int(_fenv("CAIRN_TAIL", 1))
# substitution matrix transform: SM = MS * B62 + MC
MS = _fenv("CAIRN_MS", 1.0)
MC = _fenv("CAIRN_MC", 0.0)
USEW = int(_fenv("CAIRN_W", 1))
# force full consumption (no end-cell search): 0 = dovetail end search
FORCE = int(_fenv("CAIRN_FORCE", 1))

set_matrix(MS, MC)


# ------------------------------------------------------------------ io

def read_fasta(path):
    names, seqs = [], []
    name, buf = None, []
    with open(path, "r") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s[0] == ">":
                if name is not None:
                    seqs.append("".join(buf))
                hdr = s[1:].replace(",", " ").split()
                if not hdr:
                    raise ValueError("empty sequence name")
                name = hdr[0]
                names.append(name)
                buf = []
            else:
                buf.append(s)
    if name is not None:
        seqs.append("".join(buf))
    if not names:
        raise ValueError("no sequences in %s" % path)
    if len(set(names)) != len(names):
        raise ValueError("duplicate sequence names in %s" % path)
    return names, seqs


def encode(seq):
    b = np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)
    code = np.full(len(b), XC, np.uint8)
    for i, ch in enumerate(AA20):
        code[b == ord(ch)] = i
    return code


class Aln:
    """mat: (n, L) uint8 residue codes with GAPC for gaps.
    chars: list of n ungapped original strings, row-aligned with mat.
    names: list of n sequence names, row-aligned with mat."""

    __slots__ = ("mat", "chars", "names")

    def __init__(self, mat, chars, names):
        self.mat = mat
        self.chars = chars
        self.names = names


# ------------------------------------------------------- column counts

def col_counts(mat, w=None):
    """(L, 22) counts per column (codes 0..21); weighted if w given."""
    n, L = mat.shape
    idx = mat.astype(np.int64)
    idx += NSTATE * np.arange(L, dtype=np.int64)
    if w is None:
        c = np.bincount(idx.ravel(), minlength=L * NSTATE)
        c = c.astype(np.float64)
    else:
        we = np.repeat(w.astype(np.float64), L)
        c = np.bincount(idx.ravel(), weights=we, minlength=L * NSTATE)
    return c.reshape(L, NSTATE)


def henikoff_weights(mat):
    n, L = mat.shape
    if n <= 1:
        return np.ones(1)
    full = col_counts(mat)                       # (L, 22)
    k = (full > 0).sum(1)                        # distinct states incl gap
    own = full[np.arange(L), mat]                # (n, L) own state counts
    ok = k > 1
    contrib = np.where(ok[None, :], 1.0 / (k[None, :] * np.maximum(own, 1.0)),
                       0.0)
    w = contrib.mean(1)
    tot = w.sum()
    if tot <= 1e-12:
        return np.ones(n)
    w *= n / tot
    return w


# ------------------------------------------------------- profile DP

def align_mats(matA, matB, go=None, ge=None):
    if go is None:
        go = GO
    if ge is None:
        ge = GE
    """Align two profiles; returns merged (nA+nB, Lm) uint8 matrix."""
    nA, LA = matA.shape
    nB, LB = matB.shape
    if LA == 0:
        return np.vstack([np.full((nA, LB), GAPC, np.uint8), matB])
    if LB == 0:
        return np.vstack([matA, np.full((nB, LA), GAPC, np.uint8)])

    wA = henikoff_weights(matA)
    wB = henikoff_weights(matB)
    cntA = col_counts(matA, wA)
    cntB = col_counts(matB, wB)
    resA = cntA[:, :21]
    resB = cntB[:, :21]
    S = (resA @ SM) @ resB.T                     # (LA, LB) raw WSP pairs
    NresA = resA.sum(1)
    NresB = resB.sum(1)
    GoA = -go * NresA
    GeA = -ge * NresA
    GoB = -go * NresB
    GeB = -ge * NresB

    CxA = np.zeros(LA + 1)
    CxA[1:] = np.cumsum(GeA)                     # CxA[i] = sum(GeA[:i])
    CxB = np.zeros(LB + 1)
    CxB[1:] = np.cumsum(GeB)

    NEG = -1e9
    NEGT = -5e8

    Mt = np.full((LA + 1, LB + 1), NEG)
    Xt = np.full((LA + 1, LB + 1), NEG)
    Yt = np.full((LA + 1, LB + 1), NEG)
    Mt[0, 0] = 0.0
    if LEAD == 0:                                # free leading blocks
        Xt[1:, 0] = 0.0
        Yt[0, 1:] = 0.0
    elif LEAD == 1:                              # extension-only leading
        Xt[1:, 0] = -CxA[1:]
        Yt[0, 1:] = -CxB[1:]
    else:                                        # fully charged leading
        Xt[1:, 0] = -(GoA[0] + CxA[1:] - GeA[0])
        Yt[0, 1:] = -(GoB[0] + CxB[1:] - GeB[0])

    R = np.full(LB + 1, NEG)                     # running max of M-sources
    for i in range(1, LA + 1):
        pM = Mt[i - 1, :LB]
        pX = Xt[i - 1, :LB]
        pY = Yt[i - 1, :LB]
        best = np.maximum(np.maximum(pM, pX), pY)
        Mrow = np.empty(LB + 1)
        Mrow[0] = NEG
        np.maximum(best + S[i - 1], NEG, out=Mrow[1:])
        Xrow = np.empty(LB + 1)
        Xrow[0] = 0.0
        np.maximum(R[1:] + CxA[i], NEG, out=Xrow[1:])
        Mt[i] = Mrow
        Xt[i] = Xrow
        # update source pool with row i (k = i)
        if i < LA:
            cand = Mrow + (GoA[i] - CxA[i + 1])
            np.maximum(cand, NEG, out=cand)
            np.maximum(R, cand, out=R)
        # Y row: prefix max over k < j
        Bv = Mrow[:LB] + (GoB[:LB] - CxB[1:LB + 1])
        np.maximum.accumulate(Bv, out=Bv)
        Yrow = np.empty(LB + 1)
        Yrow[0] = NEG
        np.maximum(Bv + CxB[1:LB + 1], NEG, out=Yrow[1:])
        Yt[i] = Yrow

    # end-cell choice: unaligned suffixes are appended; the gap runs they
    # create are charged per the terminal-gap mode so the DP objective
    # equals the SP score of the produced alignment
    if FORCE:
        bi, bj = LA, LB
        bst = int(np.argmax((Mt[LA, LB], Xt[LA, LB], Yt[LA, LB])))
        if Mt[LA, LB] <= NEGT and Xt[LA, LB] <= NEGT and Yt[LA, LB] <= NEGT:
            bi = bj = 0
            bst = 0
    else:
        qpre = LB - np.arange(LB + 1)
        bestval = NEG
        bi = bj = bst = 0
        for i in range(1, LA + 1):
            p = LA - i
            if p > 0 and TAIL == 0:
                mnq = np.minimum(p, qpre)
                charge = np.where(qpre > 0, go + ge * (mnq - 1), 0.0)
            elif p > 0 and TAIL == 1:
                charge = ge * (p + np.maximum(qpre, 0))
            elif p > 0:
                charge = (go + ge * (p - 1)) + np.where(
                    qpre > 0, go + ge * (qpre - 1), 0.0)
            else:
                charge = 0.0 if TAIL == 0 else ge * np.maximum(qpre, 0) if TAIL == 1 \
                    else np.where(qpre > 0, go + ge * (qpre - 1), 0.0)
            trio_max = np.maximum(np.maximum(Mt[i], Xt[i]), Yt[i]) - charge
            cc = int(np.argmax(trio_max))
            v = float(trio_max[cc])
            if v > bestval:
                bestval = v
                bi, bj = i, cc
                bst = int(np.argmax((Mt[i, cc], Xt[i, cc], Yt[i, cc])))

    i, j = bi, bj
    st = bst

    aidx = []                                    # A column or -1 per merged col
    bidx = []
    eps = 1e-6
    guard = 2 * (LA + LB) + 16
    while (i > 0 or j > 0) and guard > 0:
        guard -= 1
        if st == 0:                              # M
            i -= 1
            j -= 1
            aidx.append(i)
            bidx.append(j)
            if i == 0 and j == 0:
                break
            trio = (Mt[i, j], Xt[i, j], Yt[i, j])
            st = int(np.argmax(trio))
            if trio[st] <= NEGT:
                break
        elif st == 1:                            # X: A_i-1 vs gap
            c = Mt[i - 1, j] + GoA[i - 1]
            if Xt[i - 1, j] > NEGT and Xt[i - 1, j] + GeA[i - 1] >= \
                    Xt[i, j] - eps * max(1.0, abs(Xt[i, j])):
                i -= 1
                aidx.append(i)
                bidx.append(-1)
                st = 1
            else:
                # jump to source M row k*
                cand = Mt[:i, j] + (GoA[:i] - CxA[1:i + 1])
                k = int(np.argmax(cand))
                for t in range(i - 1, k - 1, -1):
                    aidx.append(t)
                    bidx.append(-1)
                i = k
                st = 0
        else:                                    # Y: gap vs B_j-1
            if Yt[i, j - 1] > NEGT and Yt[i, j - 1] + GeB[j - 1] >= \
                    Yt[i, j] - eps * max(1.0, abs(Yt[i, j])):
                j -= 1
                aidx.append(-1)
                bidx.append(j)
                st = 2
            else:
                cand = Mt[i, :j] + (GoB[:j] - CxB[1:j + 1])
                k = int(np.argmax(cand))
                for t in range(j - 1, k - 1, -1):
                    aidx.append(-1)
                    bidx.append(t)
                j = k
                st = 0
    if guard <= 0:
        raise RuntimeError("traceback overrun")

    aidx.reverse()
    bidx.reverse()
    if LA - bi <= LB - bj:                       # longer suffix last (free end)
        for t in range(bi, LA):
            aidx.append(t)
            bidx.append(-1)
        for t in range(bj, LB):
            aidx.append(-1)
            bidx.append(t)
    else:
        for t in range(bj, LB):
            aidx.append(-1)
            bidx.append(t)
        for t in range(bi, LA):
            aidx.append(t)
            bidx.append(-1)
    Lm = len(aidx)
    merged = np.full((nA + nB, Lm), GAPC, np.uint8)
    av = np.array(aidx, dtype=np.int64)
    bv = np.array(bidx, dtype=np.int64)
    am = av >= 0
    bm = bv >= 0
    if am.any():
        merged[:nA, am] = matA[:, av[am]]
    if bm.any():
        merged[nA:, bm] = matB[:, bv[bm]]
    return merged


def align_aln(alnA, alnB, go=GO, ge=GE):
    mat = align_mats(alnA.mat, alnB.mat, go, ge)
    return Aln(mat, alnA.chars + alnB.chars, alnA.names + alnB.names)


# ------------------------------------------------------------- trees

def nj_tree(D):
    """Neighbor joining. Returns (children, root); children[v] = (a, b)
    node ids for internal nodes; leaves have None."""
    n = D.shape[0]
    D = np.array(D, dtype=np.float64)
    np.fill_diagonal(D, 0.0)
    active = np.ones(n, dtype=bool)
    children = [None] * n
    row_of = list(range(n))
    r = D.sum(1)
    m = n
    nxt = n
    root = n - 1
    while m > 1:
        idx = np.flatnonzero(active)
        if m == 2:
            i, j = int(idx[0]), int(idx[1])
            children.append((row_of[i], row_of[j]))
            root = nxt
            break
        Q = (m - 2) * D - r[:, None] - r[None, :]
        Qm = np.where(active[:, None] & active[None, :], Q, math.inf)
        np.fill_diagonal(Qm, math.inf)
        flat = int(np.argmin(Qm))
        i, j = divmod(flat, n)
        dij = D[i, j]
        ri = D[i].copy()
        rj = D[j].copy()
        new = 0.5 * (ri + rj - dij)
        children.append((row_of[i], row_of[j]))
        row_of[i] = nxt
        nxt += 1
        D[i, :] = new
        D[:, i] = new
        D[i, i] = 0.0
        D[j, :] = math.inf
        D[:, j] = math.inf
        active[j] = False
        with np.errstate(all="ignore"):
            r = np.where(active, r - np.nan_to_num(ri) - np.nan_to_num(rj) + new, 0.0)
        r[i] = new[active].sum()
        m -= 1
    return children, root


def progressive(children, root, leaf_alns):
    """Iterative postorder progressive alignment. Returns (aln, rowleaf)
    where rowleaf[r] = leaf id of alignment row r."""
    out = {i: a for i, a in enumerate(leaf_alns)}
    rowleaf = {i: [i] for i in range(len(leaf_alns))}
    stack = [(root, False)]
    order = []
    while stack:
        node, done = stack.pop()
        if node < len(leaf_alns) and children[node] is None:
            continue
        if done:
            order.append(node)
        else:
            stack.append((node, True))
            a, b = children[node]
            stack.append((a, False))
            stack.append((b, False))
    for node in order:
        a, b = children[node]
        aln = align_aln(out[a], out[b])
        rowleaf[node] = rowleaf[a] + rowleaf[b]
        del out[a], out[b], rowleaf[a], rowleaf[b]
        out[node] = aln
    return out[root], rowleaf[root]


def node_leaves(children, root, n_leaves):
    """leaf set per node; returns list of np arrays indexed by node id."""
    n_nodes = len(children)
    leaves = [None] * n_nodes
    stack = [(root, False)]
    while stack:
        node, done = stack.pop()
        ch = children[node]
        if ch is None:
            leaves[node] = np.array([node], dtype=np.int64)
            continue
        if done:
            leaves[node] = np.concatenate((leaves[ch[0]], leaves[ch[1]]))
        else:
            stack.append((node, True))
            stack.append((ch[0], False))
            stack.append((ch[1], False))
    return leaves


# --------------------------------------------------------- distances

def kmer_dist(mats, k=KMERMER):
    n = len(mats)
    K = 20 ** k
    V = np.zeros((n, K), dtype=np.float32)
    for s, m in enumerate(mats):
        L = len(m)
        if L < k:
            continue
        h = np.zeros(L - k + 1, dtype=np.int64)
        valid = np.ones(L - k + 1, dtype=bool)
        for d in range(k):
            c = m[d:L - k + 1 + d].astype(np.int64)
            valid &= c < XC
            h = h * 20 + np.where(c < XC, c, 0)
        if valid.any():
            bc = np.bincount(h[valid], minlength=K).astype(np.float32)
            V[s] = bc
    nrm = np.linalg.norm(V, axis=1)
    nrm[nrm == 0] = 1.0
    V /= nrm[:, None]
    sim = V @ V.T
    D = 1.0 - sim.astype(np.float64)
    np.fill_diagonal(D, 0.0)
    return np.clip(D, 0.0, 2.0)


def pair_dp_dist(mats):
    n = len(mats)
    D = np.zeros((n, n))
    for i in range(n):
        a = mats[i][None, :]
        for j in range(i + 1, n):
            b = mats[j][None, :]
            m2 = align_mats(a, b)
            r0, r1 = m2[0], m2[1]
            both = (r0 != GAPC) & (r1 != GAPC)
            nb = int(both.sum())
            if nb == 0:
                p = 1.0
            else:
                mism = int((r0[both] != r1[both]).sum())
                p = mism / nb
            p = min(p, 0.94)
            d = -math.log(max(1.0 - p - p * p / 5.0, 1e-3))
            D[i, j] = D[j, i] = min(d, 10.0)
    return D


# ---------------------------------------------------------- objectives

def gap_run_penalty(mask, go, ge):
    L = len(mask)
    if not mask.any():
        return 0.0
    m8 = mask.astype(np.int8)
    d = np.diff(m8)
    starts = np.flatnonzero(d == 1) + 1
    ends = np.flatnonzero(d == -1)
    if mask[0]:
        starts = np.concatenate(([0], starts))
    if mask[-1]:
        ends = np.concatenate((ends, [L - 1]))
    pen = 0.0
    for s, e in zip(starts.tolist(), ends.tolist()):
        ln = e - s + 1
        if s == 0:
            mode = LEAD
        elif e == L - 1:
            mode = TAIL
        else:
            mode = 2
        if mode == 0:
            continue
        if mode == 1:
            pen += ge * ln
            continue
        pen += go + ge * (ln - 1)
    return pen


def sp_exact(mat, go=None, ge=None):
    if go is None:
        go = GO
    if ge is None:
        ge = GE
    """Sum-of-pairs with affine gaps; terminals per LEAD/TAIL mode."""
    n, L = mat.shape
    res = mat != GAPC
    codes = np.where(res, mat, 0)
    total = 0.0
    for i in range(n):
        ri = res[i]
        ci = codes[i]
        for j in range(i + 1, n):
            rj = res[j]
            b = ri & rj
            if b.any():
                total += SM[ci[b], codes[j][b]].sum()
            total -= gap_run_penalty(~ri & rj, go, ge)
            total -= gap_run_penalty(ri & ~rj, go, ge)
    return total


def sp_cols(mat, go=None, ge=None):
    if go is None:
        go = GO
    if ge is None:
        ge = GE
    """Column-wise SP approximation with linear gap costs."""
    n, L = mat.shape
    cnt = col_counts(mat)                    # (L, 22)
    res = cnt[:, :21]
    Nres = res.sum(1)
    G = cnt[:, 21]
    pair = ((res @ SM) * res).sum(1) * 0.5
    pen = ge * float((G * Nres).sum())
    rs = (G > 0)
    rs[1:] &= (G[:-1] == 0)
    pen += go * float((G * Nres * rs).sum())
    return float(pair.sum()) - pen


def msa_score(mat, n):
    if n <= EXACT_OBJ_MAXN:
        return sp_exact(mat)
    return sp_cols(mat)


# ------------------------------------------------------------ refine

def compress(mat):
    keep = (mat != GAPC).any(0)
    return np.ascontiguousarray(mat[:, keep])


def refine(aln, rowleaf, children, root, n_leaves, deadline, rng):
    leaves = node_leaves(children, root, n_leaves)
    all_idx = np.arange(n_leaves)
    edges = []
    for v in range(len(children)):
        if v == root or children[v] is None:
            continue
        edges.append(leaves[v])
    rng.shuffle(edges)
    cur = aln
    rowleaf_cur = np.array(rowleaf, dtype=np.int64)
    rowpos = np.empty(n_leaves, dtype=np.int64)
    rowpos[rowleaf_cur] = np.arange(n_leaves)
    best = msa_score(cur.mat, n_leaves)
    for _ in range(REFINE_PASSES):
        if time.time() > deadline:
            break
        improved = False
        for ls in edges:
            if time.time() > deadline:
                break
            rest = np.setdiff1d(all_idx, ls, assume_unique=True)
            if len(ls) == 0 or len(rest) == 0:
                continue
            ra = rowpos[ls]
            rb = rowpos[rest]
            subA = compress(cur.mat[ra])
            subB = compress(cur.mat[rb])
            merged = align_mats(subA, subB)
            chars = [cur.chars[i] for i in ra] + [cur.chars[i] for i in rb]
            nms = [cur.names[i] for i in ra] + [cur.names[i] for i in rb]
            s = msa_score(merged, n_leaves)
            if s > best + 1e-4:
                cur = Aln(merged, chars, nms)
                rowleaf_cur = np.concatenate((rowleaf_cur[ra], rowleaf_cur[rb]))
                rowpos = np.empty(n_leaves, dtype=np.int64)
                rowpos[rowleaf_cur] = np.arange(n_leaves)
                best = s
                improved = True
        if not improved:
            break
    return cur


# -------------------------------------------------------------- main

def write_afa(path, names, chars, mat):
    n, L = mat.shape
    dash = ord("-")
    with open(path, "w") as fh:
        for r in range(n):
            out = np.full(L, dash, dtype=np.uint8)
            resmask = mat[r] != GAPC
            row_chars = chars[r]
            out[resmask] = np.frombuffer(row_chars.encode("ascii", "replace"),
                                         dtype=np.uint8)[:int(resmask.sum())]
            s = out.tobytes().decode("ascii")
            fh.write(">%s\n" % names[r])
            for cc in range(0, L, 60):
                fh.write(s[cc:cc + 60])
                fh.write("\n")


def align_family(names, seqs):
    chars = []
    for s in seqs:
        chars.append("".join(ch for ch in s if ch not in GAP_CHARS and ch != " "))
    mats = [encode(c) for c in chars]
    n = len(mats)
    if n == 1:
        return (Aln(mats[0][None, :], chars, list(names)), None, None, n, None)
    Lmax = max(len(m) for m in mats)
    if n <= PAIR_DIST_MAXN and Lmax <= PAIR_DIST_MAXL:
        D = pair_dp_dist(mats)
    else:
        D = kmer_dist(mats)
    children, root = nj_tree(D)
    leaf_alns = [Aln(m[None, :], [ch], [nm])
                 for m, ch, nm in zip(mats, chars, names)]
    aln, rowleaf = progressive(children, root, leaf_alns)
    return aln, children, root, n, rowleaf


def main(argv):
    if len(argv) < 3:
        sys.stderr.write("usage: cairn.py in.fasta out.afa [threads]\n")
        return 2
    inpath, outpath = argv[1], argv[2]
    names, seqs = read_fasta(inpath)
    aln, children, root, n, rowleaf = align_family(names, seqs)
    if children is not None:
        deadline = T_START + BUDGET
        rng = random.Random(SEED)
        aln = refine(aln, rowleaf, children, root, n, deadline, rng)
    write_afa(outpath, aln.names, aln.chars, aln.mat)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
