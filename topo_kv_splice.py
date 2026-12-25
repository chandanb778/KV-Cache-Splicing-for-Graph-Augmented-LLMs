"""
topo_kv_splice.py
=================
Reference prototype of "A Compositional Topological Key-Value Cache Splicing
System for Graph-Augmented LLMs" (VIIT Pune, college patent project).

Pure NumPy + NetworkX so it runs on any laptop (no GPU / PyTorch needed).
The transformer here is a small randomly-initialised decoder with RoPE; it is
used to measure the *mechanics* of the method (FLOPs, cache reuse, numerical
deviation from a full prefill). Swapping in a real LLM is a drop-in change of
the `MiniDecoder` class (same forward / KV interface).

Pipeline (matches slide 4 of the deck)
--------------------------------------
1. Knowledge graph            -> build_kg()
2. Build memory blocks        -> KVBlockPool.build_block()  (one KV block per node,
                                 encoded at local position 0 = position independent)
3. Memory block pool          -> KVBlockPool (LRU or topology-aware eviction)
4. Splice for the question    -> TopoSplicer.splice()  (RoPE re-alignment)
                                 TopoSplicer.topo_mask() (graph-structured attention map)
                                 TopoSplicer.recompute() (anchor-token re-binding)
5. Answer generation          -> TopoSplicer.answer()

Baselines
---------
GraphRAGBaseline  : linearise subgraph to text, full prefill every query.
SubGCacheBaseline : cluster past queries, cache one prefix per cluster,
                    reuse only if the new query's subgraph is contained in it.
"""
from __future__ import annotations

import math
import random
import time
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

# =============================================================================
# 1. Knowledge graph (synthetic biomedical-style schema, codes not real facts)
# =============================================================================
SCHEMA = [  # (source type, relation, target type)
    ("S", "indicates", "D"),        # symptom  -> disease
    ("D", "associated_with", "G"),  # disease  -> gene
    ("G", "targeted_by", "R"),      # gene     -> drug
    ("R", "treats", "D"),           # drug     -> disease (creates cycles)
]
TYPE_NAME = {"S": "symptom", "D": "disease", "G": "gene", "R": "drug"}
TYPE_COLOR = {"S": "#4C78A8", "D": "#E45756", "G": "#54A24B", "R": "#B279A2"}


def build_kg(n_per_type=None, out_degree=None, seed=0) -> nx.DiGraph:
    """Random typed knowledge graph. Node ids look like S07, D03, G12, R05."""
    n_per_type = n_per_type or {"S": 40, "D": 25, "G": 30, "R": 20}
    out_degree = out_degree or {"S": 3, "D": 3, "G": 2, "R": 1}
    rng = random.Random(seed)
    G = nx.DiGraph()
    nodes = {t: [f"{t}{i:02d}" for i in range(n)] for t, n in n_per_type.items()}
    for t, ns in nodes.items():
        for n in ns:
            G.add_node(n, ntype=t)
    # preferential attachment on targets -> realistic hub nodes
    for src_t, rel, dst_t in SCHEMA:
        weights = [1.0 / (i + 1) ** 0.8 for i in range(len(nodes[dst_t]))]
        for s in nodes[src_t]:
            picked = set()
            while len(picked) < out_degree[src_t]:
                picked.add(rng.choices(nodes[dst_t], weights=weights)[0])
            for d in sorted(picked):
                G.add_edge(s, d, rel=rel)
    return G


def node_text(G: nx.DiGraph, n: str) -> str:
    """Textual 'fact cluster' for one node: identity + its outgoing facts."""
    parts = [f"{n} is a {TYPE_NAME[G.nodes[n]['ntype']]} ."]
    for _, d, a in sorted(G.out_edges(n, data=True)):
        parts.append(f"{n} {a['rel']} {d} .")
    return " ".join(parts)


# =============================================================================
# Queries + retrieval
# =============================================================================
TEMPLATES = {
    1: "question : which disease does {s} indicate ? answer :",
    2: "question : which gene is associated with the disease that {s} indicates ? answer :",
    3: "question : which drug targets a gene of the disease that {s} indicates ? answer :",
    "bridge": "question : how is {s} connected to {t} ? answer :",
}


@dataclass
class Query:
    text: str
    kind: str                 # "1hop" | "2hop" | "3hop" | "bridge"
    seeds: tuple
    nodes: list               # retrieved nodes, topology (BFS) ordered
    edges: set                # retrieved edges (u, v)


def retrieve_khop(G, seed, hops, fanout=None):
    """Typed BFS along out-edges. Returns BFS-ordered nodes and tree edges."""
    order, seen, edges = [seed], {seed}, set()
    frontier = [seed]
    for _ in range(hops):
        nxt = []
        for u in frontier:
            succ = sorted(G.successors(u))
            if fanout:
                succ = succ[:fanout]
            for v in succ:
                edges.add((u, v))
                if v not in seen:
                    seen.add(v)
                    order.append(v)
                    nxt.append(v)
        frontier = nxt
    return order, edges


def retrieve_bridge(G, s, t, max_paths=3):
    """Nodes on up to `max_paths` shortest undirected paths between s and t."""
    U = G.to_undirected(as_view=True)
    try:
        paths = list(nx.all_shortest_paths(U, s, t))[:max_paths]
    except nx.NetworkXNoPath:
        paths = [[s], [t]]
    order, seen, edges = [], set(), set()
    for p in paths:
        for i, n in enumerate(p):
            if n not in seen:
                seen.add(n)
                order.append(n)
            if i:
                a, b = p[i - 1], n
                edges.add((a, b) if G.has_edge(a, b) else (b, a))
    return order, edges


def make_query(G, kind, s, t=None, fanout=None):
    if kind == "bridge":
        nodes, edges = retrieve_bridge(G, s, t)
        return Query(TEMPLATES["bridge"].format(s=s, t=t), kind, (s, t), nodes, edges)
    h = int(kind[0])
    nodes, edges = retrieve_khop(G, s, h, fanout)
    return Query(TEMPLATES[h].format(s=s), kind, (s,), nodes, edges)


def sample_workload(G, n, kinds, seed=0, zipf_a=1.1, seed_pool=None):
    """Zipf-distributed seed popularity (a few symptoms are asked about a lot)."""
    rng = random.Random(seed)
    S = seed_pool or sorted(n for n, d in G.nodes(data=True) if d["ntype"] == "S")
    R = sorted(n for n, d in G.nodes(data=True) if d["ntype"] == "R")
    w = [1.0 / (i + 1) ** zipf_a for i in range(len(S))]
    out = []
    for _ in range(n):
        kind = rng.choice(kinds)
        s = rng.choices(S, weights=w)[0]
        t = rng.choice(R) if kind == "bridge" else None
        out.append(make_query(G, kind, s, t))
    return out


# =============================================================================
# Tokeniser (word level, enough for the synthetic KG)
# =============================================================================
class Vocab:
    def __init__(self, G):
        words = set()
        for n in G.nodes:
            words.update(node_text(G, n).split())
        for t in TEMPLATES.values():
            words.update(t.replace("{s}", "").replace("{t}", "").split())
        words.update(G.nodes)
        self.itos = ["<pad>"] + sorted(words)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, text):
        return np.array([self.stoi[w] for w in text.split()], dtype=np.int64)

    def decode(self, ids):
        return " ".join(self.itos[i] for i in ids)

    def __len__(self):
        return len(self.itos)


# =============================================================================
# Mini decoder-only transformer with RoPE (NumPy)
# =============================================================================
def _rms(x, eps=1e-6):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def _gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def _softmax(x, axis=-1):
    x = x - x.max(axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis, keepdims=True)


class FlopCounter:
    def __init__(self):
        self.total = 0

    def add(self, n):
        self.total += int(n)


class MiniDecoder:
    """Pre-norm decoder, RoPE, untied unembedding. KV layout: [H, T, dh] per layer.

    Keys are stored *after* RoPE at local positions. Because RoPE rotations
    compose (R(p+d) = R(d) R(p)), a block encoded at position 0 can be moved
    to any offset by `rope_shift`, which is exact for intra-block attention.
    """

    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=4, d_ff=512,
                 qk_gain=1.5, seed=0, rope_theta=10000.0):
        rng = np.random.default_rng(seed)
        self.V, self.d, self.H, self.L, self.dff = vocab_size, d_model, n_heads, n_layers, d_ff
        self.dh = d_model // n_heads
        f32 = np.float32
        s = 1.0 / math.sqrt(d_model)
        self.E = rng.normal(0, 1, (vocab_size, d_model)).astype(f32)
        self.layers = []
        for _ in range(n_layers):
            self.layers.append(dict(
                Wq=(rng.normal(0, s * qk_gain, (d_model, d_model))).astype(f32),
                Wk=(rng.normal(0, s * qk_gain, (d_model, d_model))).astype(f32),
                Wv=(rng.normal(0, s, (d_model, d_model))).astype(f32),
                Wo=(rng.normal(0, s, (d_model, d_model))).astype(f32),
                W1=(rng.normal(0, s, (d_model, d_ff))).astype(f32),
                W2=(rng.normal(0, 1 / math.sqrt(d_ff), (d_ff, d_model))).astype(f32),
            ))
        # separate (untied) unembedding so logits are not dominated by the
        # current token's own embedding; std chosen to give logits ~N(0, 2^2)
        self.U = rng.normal(0, 2.0 / math.sqrt(d_model), (d_model, vocab_size)).astype(f32)
        self.inv_freq = (rope_theta ** (-np.arange(0, self.dh, 2) / self.dh)).astype(np.float64)
        self.flops = FlopCounter()

    # ---- RoPE ---------------------------------------------------------------
    def rope(self, x, pos):
        """x [H,T,dh], pos [T] (int or float)."""
        ang = np.asarray(pos, dtype=np.float64)[:, None] * self.inv_freq[None, :]
        cos, sin = np.cos(ang).astype(x.dtype), np.sin(ang).astype(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = x1 * cos - x2 * sin
        out[..., 1::2] = x1 * sin + x2 * cos
        return out

    def rope_shift(self, k, delta):
        """Re-position already-rotated keys by `delta` positions (exact)."""
        if delta == 0:
            return k
        self.flops.add(6 * k.size)
        return self.rope(k, np.full(k.shape[1], delta))

    # ---- helpers --------------------------------------------------------------
    def _split(self, x):  # [T,d] -> [H,T,dh]
        return x.reshape(x.shape[0], self.H, self.dh).transpose(1, 0, 2)

    def _merge(self, x):  # [H,T,dh] -> [T,d]
        return x.transpose(1, 0, 2).reshape(x.shape[1], self.d)

    def _proj_flops(self, T):
        d, f = self.d, self.dff
        return T * (2 * 4 * d * d + 2 * 2 * d * f)

    def _attend(self, q, K, V, mask):
        att = np.einsum("htd,hsd->hts", q, K) / math.sqrt(self.dh)
        att = np.where(mask[None], att, -1e30)
        p = _softmax(att, -1)
        self.flops.add(4 * self.d * int(mask.sum()))  # sparse-kernel accounting
        return np.einsum("hts,hsd->htd", p, V)

    # ---- full forward over new tokens, optional past KV -----------------------
    def forward(self, ids, pos, past=None, mask=None):
        """Returns (final hidden [T,d], logits [T,V], kv list[(K,V)] for new tokens)."""
        T = len(ids)
        Tp = 0 if past is None else past[0][0].shape[1]
        if mask is None:
            mask = np.arange(Tp + T)[None, :] <= (Tp + np.arange(T))[:, None]
        x = self.E[ids].copy()
        kv = []
        for l, P in enumerate(self.layers):
            h = _rms(x)
            q = self.rope(self._split(h @ P["Wq"]), pos)
            k = self.rope(self._split(h @ P["Wk"]), pos)
            v = self._split(h @ P["Wv"])
            K = k if past is None else np.concatenate([past[l][0], k], 1)
            Vv = v if past is None else np.concatenate([past[l][1], v], 1)
            x = x + self._merge(self._attend(q, K, Vv, mask)) @ P["Wo"]
            x = x + _gelu(_rms(x) @ P["W1"]) @ P["W2"]
            kv.append((k, v))
        self.flops.add(self.L * self._proj_flops(T))
        hf = _rms(x)
        return hf, hf @ self.U, kv

    # ---- selective recompute inside an existing (spliced) cache ---------------
    def recompute(self, ids_sel, pos_sel, sel_idx, Ks, Vs, mask):
        """Re-encode tokens `sel_idx` layer by layer, writing fresh K/V into
        Ks/Vs in place; every other token keeps its cached K/V."""
        x = self.E[ids_sel].copy()
        for l, P in enumerate(self.layers):
            h = _rms(x)
            q = self.rope(self._split(h @ P["Wq"]), pos_sel)
            k = self.rope(self._split(h @ P["Wk"]), pos_sel)
            v = self._split(h @ P["Wv"])
            Ks[l][:, sel_idx] = k
            Vs[l][:, sel_idx] = v
            x = x + self._merge(self._attend(q, Ks[l], Vs[l], mask)) @ P["Wo"]
            x = x + _gelu(_rms(x) @ P["W1"]) @ P["W2"]
        self.flops.add(self.L * self._proj_flops(len(sel_idx)))

    def kv_bytes_per_token(self, dtype_bytes=2):
        return 2 * self.L * self.d * dtype_bytes


# =============================================================================
# 2-3. Memory blocks + pool
# =============================================================================
@dataclass
class KVBlock:
    node: str
    ids: np.ndarray
    K: list            # per layer [H, n, dh], rotated at local positions 0..n-1
    V: list
    build_flops: int

    @property
    def n(self):
        return len(self.ids)


class KVBlockPool:
    """Pool of position-independent per-node KV blocks.

    policy = "lru"  : classic least-recently-used eviction
    policy = "lfu"  : decayed-frequency only (ablation without topology)
    policy = "topo" : topology-aware eviction; score = decayed hit frequency
                      x (1 + log(1 + graph degree)); hub nodes that sit on many
                      multi-hop paths are kept preferentially.
    """

    def __init__(self, model, vocab, G, capacity_tokens=None, policy="lru", decay=0.999,
                 simulate=False):
        self.m, self.vocab, self.G = model, vocab, G
        self.simulate = simulate  # True: track sizes/hits only, skip tensor math
        self.capacity, self.policy, self.decay = capacity_tokens, policy, decay
        self.blocks: OrderedDict[str, KVBlock] = OrderedDict()
        self.freq = defaultdict(float)
        self.hits = self.misses = 0
        self.build_flops = 0
        self.used_tokens = 0
        self._tick = 0
        self._last = defaultdict(int)

    def _eff(self, n):  # exponentially time-decayed access frequency (lazy)
        return self.freq[n] * self.decay ** (self._tick - self._last[n])

    def build_block(self, node) -> KVBlock:
        ids = self.vocab.encode(node_text(self.G, node))
        if self.simulate:
            return KVBlock(node, ids, [], [], 0)
        f0 = self.m.flops.total
        _, _, kv = self.m.forward(ids, np.arange(len(ids)))
        cost = self.m.flops.total - f0
        self.build_flops += cost
        return KVBlock(node, ids, [k for k, _ in kv], [v for _, v in kv], cost)

    def build_all(self, nodes=None):
        for n in (nodes or list(self.G.nodes)):
            if n not in self.blocks:
                self._insert(self.build_block(n))
        return self

    def _score(self, n):
        if self.policy == "lfu":  # ablation: frequency only, no topology
            return self._eff(n)
        return self._eff(n) * (1 + math.log1p(self.G.degree(n)))

    def _evict_until(self, need):
        while self.capacity and self.used_tokens + need > self.capacity and self.blocks:
            if self.policy == "lru":
                victim = next(iter(self.blocks))
            else:
                victim = min(self.blocks, key=self._score)
            self.used_tokens -= self.blocks.pop(victim).n

    def _insert(self, b):
        self._evict_until(b.n)
        self.blocks[b.node] = b
        self.used_tokens += b.n

    def get(self, node) -> KVBlock:
        self._tick += 1
        self.freq[node] = self._eff(node) + 1.0
        self._last[node] = self._tick
        if node in self.blocks:
            self.hits += 1
            self.blocks.move_to_end(node)
            return self.blocks[node]
        self.misses += 1
        b = self.build_block(node)
        self._insert(b)
        return b

    def memory_bytes(self, dtype_bytes=2):
        return self.used_tokens * self.m.kv_bytes_per_token(dtype_bytes)


# =============================================================================
# 4-5. Splicing, topological attention map, anchor re-binding, answer
# =============================================================================
@dataclass
class SplicedContext:
    nodes: list
    ids: np.ndarray
    pos: np.ndarray
    Ks: list
    Vs: list
    spans: list                     # (start, end) per node
    block_of: np.ndarray            # block index per token


class TopoSplicer:
    def __init__(self, model, pool, G):
        self.m, self.pool, self.G = model, pool, G

    # -- splice: fetch blocks, re-align RoPE, concatenate --------------------
    def splice(self, nodes) -> SplicedContext:
        Ks = [[] for _ in range(self.m.L)]
        Vs = [[] for _ in range(self.m.L)]
        ids, spans, block_of, off = [], [], [], 0
        for bi, n in enumerate(nodes):
            b = self.pool.get(n)
            for l in range(self.m.L):
                Ks[l].append(self.m.rope_shift(b.K[l], off))
                Vs[l].append(b.V[l])
            ids.append(b.ids)
            spans.append((off, off + b.n))
            block_of += [bi] * b.n
            off += b.n
        return SplicedContext(
            nodes, np.concatenate(ids), np.arange(off),
            [np.concatenate(k, 1) for k in Ks], [np.concatenate(v, 1) for v in Vs],
            spans, np.array(block_of))

    # -- graph-structured attention map -------------------------------------
    def block_adjacency(self, ctx, edges=None):
        """A[i,j]=True if block i and block j are linked in the KG (either
        direction) or i==j. If `edges` is given, only retrieved edges count."""
        nb = len(ctx.nodes)
        A = np.eye(nb, dtype=bool)
        idx = {n: i for i, n in enumerate(ctx.nodes)}
        src = edges if edges is not None else [
            (u, v) for u in ctx.nodes for v in self.G.successors(u) if v in idx]
        for u, v in src:
            if u in idx and v in idx:
                A[idx[u], idx[v]] = A[idx[v], idx[u]] = True
        return A

    def topo_mask(self, ctx, rows, edges=None, causal=True):
        """Token-level mask [len(rows), T]: token i may attend token j iff their
        blocks are adjacent in the graph (and j <= i if causal)."""
        A = self.block_adjacency(ctx, edges)
        T = len(ctx.ids)
        bo = ctx.block_of
        M = A[bo[rows]][:, bo]                       # [R, T]
        if causal:
            M &= np.arange(T)[None, :] <= np.asarray(rows)[:, None]
        return M

    # -- choose which tokens to re-bind --------------------------------------
    def select_tokens(self, ctx, ratio, strategy="anchor", seed=0):
        T = len(ctx.ids)
        budget = int(round(ratio * T))
        if budget == 0 or strategy == "none":
            return np.array([], dtype=np.int64)
        if strategy == "random":
            rng = np.random.default_rng(seed)
            return np.sort(rng.choice(np.arange(ctx.spans[0][1], T),
                                      size=min(budget, T - ctx.spans[0][1]), replace=False))
        if strategy == "anchor":
            # Anchor tokens = first tokens of each spliced block (node identity
            # tokens). They are the tokens whose context was most truncated by
            # independent encoding (each block has its own attention sink).
            # Round-robin over blocks 1..n (block 0 is already exact).
            picks, k = [], 0
            while len(picks) < budget:
                added = False
                for s, e in ctx.spans[1:]:
                    if s + k < e and len(picks) < budget:
                        picks.append(s + k)
                        added = True
                if not added:
                    break
                k += 1
            return np.array(sorted(picks), dtype=np.int64)
        raise ValueError(strategy)

    def recompute(self, ctx, sel, edges=None, mask_mode="topo"):
        if len(sel) == 0:
            return
        if mask_mode == "topo":
            M = self.topo_mask(ctx, sel, edges)
        else:  # plain causal over the whole spliced context
            M = np.arange(len(ctx.ids))[None, :] <= sel[:, None]
        self.m.recompute(ctx.ids[sel], ctx.pos[sel], sel, ctx.Ks, ctx.Vs, M)

    # -- full pipeline -------------------------------------------------------
    def answer(self, q: Query, vocab, ratio=0.15, strategy="anchor", mask_mode="topo"):
        f0, t0 = self.m.flops.total, time.perf_counter()
        ctx = self.splice(q.nodes)
        sel = self.select_tokens(ctx, ratio, strategy)
        self.recompute(ctx, sel, q.edges, mask_mode)
        qids = vocab.encode(q.text)
        T = len(ctx.ids)
        h, logits, _ = self.m.forward(qids, T + np.arange(len(qids)),
                                      past=list(zip(ctx.Ks, ctx.Vs)))
        return dict(hidden=h, logits=logits, ctx=ctx, n_recomputed=len(sel),
                    flops=self.m.flops.total - f0, seconds=time.perf_counter() - t0,
                    ctx_tokens=T, q_tokens=len(qids))


# =============================================================================
# Baselines
# =============================================================================
def linearize(G, nodes):
    return " ".join(node_text(G, n) for n in nodes)


class GraphRAGBaseline:
    """Linearise retrieved subgraph to text and prefill it from scratch."""

    def __init__(self, model, vocab, G):
        self.m, self.vocab, self.G = model, vocab, G

    def answer(self, q: Query):
        f0, t0 = self.m.flops.total, time.perf_counter()
        ctx = self.vocab.encode(linearize(self.G, q.nodes))
        qids = self.vocab.encode(q.text)
        ids = np.concatenate([ctx, qids])
        h, logits, _ = self.m.forward(ids, np.arange(len(ids)))
        return dict(hidden=h[len(ctx):], logits=logits[len(ctx):],
                    flops=self.m.flops.total - f0, seconds=time.perf_counter() - t0,
                    ctx_tokens=len(ctx), q_tokens=len(qids))


class SubGCacheBaseline:
    """Simplified SubGCache: cluster historical queries by subgraph overlap,
    build one representative (union) subgraph per cluster, cache its prefix KV.
    A new query reuses a cluster cache only if all its nodes are contained in
    the representative; otherwise it falls back to a full prefill."""

    def __init__(self, model, vocab, G, n_clusters=8, max_rep_nodes=40, seed=0):
        self.m, self.vocab, self.G = model, vocab, G
        self.k, self.max_rep, self.seed = n_clusters, max_rep_nodes, seed
        self.reps, self.cache = [], []
        self.offline_flops = 0
        self.hits = self.misses = 0

    @staticmethod
    def _jac(a, b):
        return len(a & b) / max(1, len(a | b))

    def fit(self, history):
        rng = random.Random(self.seed)
        sets = [set(q.nodes) for q in history]
        cents = [sets[i] for i in rng.sample(range(len(sets)), self.k)]
        for _ in range(10):  # k-medoids style on Jaccard
            groups = [[] for _ in cents]
            for s in sets:
                groups[max(range(len(cents)), key=lambda c: self._jac(s, cents[c]))].append(s)
            cents = [max(g, key=lambda s: sum(self._jac(s, o) for o in g)) if g else cents[i]
                     for i, g in enumerate(groups)]
        f0 = self.m.flops.total
        for g in groups:
            cnt = defaultdict(int)
            for s in g:
                for n in s:
                    cnt[n] += 1
            rep = [n for n, _ in sorted(cnt.items(), key=lambda x: -x[1])][: self.max_rep]
            if not rep:
                continue
            ids = self.vocab.encode(linearize(self.G, rep))
            _, _, kv = self.m.forward(ids, np.arange(len(ids)))
            self.reps.append(set(rep))
            self.cache.append((ids, kv))
        self.offline_flops = self.m.flops.total - f0
        return self

    def answer(self, q: Query):
        f0, t0 = self.m.flops.total, time.perf_counter()
        need = set(q.nodes)
        cand = [i for i, r in enumerate(self.reps) if need <= r]
        qids = self.vocab.encode(q.text)
        if cand:
            self.hits += 1
            i = min(cand, key=lambda i: len(self.reps[i]))
            ids, kv = self.cache[i]
            h, logits, _ = self.m.forward(qids, len(ids) + np.arange(len(qids)), past=kv)
            T, hit = len(ids), True
        else:
            self.misses += 1
            ctx = self.vocab.encode(linearize(self.G, q.nodes))
            ids = np.concatenate([ctx, qids])
            h, logits, _ = self.m.forward(ids, np.arange(len(ids)))
            h, logits, T, hit = h[len(ctx):], logits[len(ctx):], len(ctx), False
        return dict(hidden=h, logits=logits, flops=self.m.flops.total - f0,
                    seconds=time.perf_counter() - t0, ctx_tokens=T, hit=hit)


# =============================================================================
# Metrics
# =============================================================================
def fidelity(ref, test):
    """Compare answer-position outputs of a method against full-prefill reference."""
    a, b = ref["hidden"][-1], test["hidden"][-1]
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    p = _softmax(ref["logits"][-1].astype(np.float64))
    q = _softmax(test["logits"][-1].astype(np.float64))
    kl = float((p * (np.log(p + 1e-12) - np.log(q + 1e-12))).sum())
    top1 = bool(p.argmax() == q.argmax())
    t5a, t5b = set(np.argsort(-p)[:5]), set(np.argsort(-q)[:5])
    return dict(cos=cos, kl=kl, top1=top1, top5=len(t5a & t5b) / 5)


def prefill_flops_formula(T_ctx, T_q, d, L, d_ff, recompute=0, mode="full"):
    """Analytic prefill FLOPs (dense attention) for scaling projections."""
    proj = lambda T: L * T * (8 * d * d + 4 * d * d_ff)
    if mode == "full":
        T = T_ctx + T_q
        return proj(T) + L * 4 * d * T * (T + 1) / 2
    # spliced: only question tokens + recomputed anchors are processed
    att = L * 4 * d * (T_q * T_ctx + T_q * (T_q + 1) / 2 + recompute * T_ctx / 2)
    return proj(T_q + recompute) + att


# =============================================================================
# Extension (E7): edge-keyed anchor cache
# =============================================================================
def tree_parents(q: Query):
    """Parent of each non-root node = first earlier node joined to it by a
    retrieved edge (either direction). Returns (parent dict, depth dict)."""
    adj = defaultdict(set)
    for u, v in q.edges:
        adj[u].add(v)
        adj[v].add(u)
    parent, depth = {}, {}
    for i, n in enumerate(q.nodes):
        cands = [u for u in q.nodes[:i] if u in adj[n]]
        if cands:
            parent[n] = cands[0]
            depth[n] = depth[cands[0]] + 1
        else:
            depth[n] = 0
    return parent, depth


class EdgeAnchorSplicer(TopoSplicer):
    """Anchor re-binding conditioned on the graph edge (parent -> child).

    The first k tokens (anchors) of each child block are re-encoded attending
    only to (i) their own block and (ii) the *raw* block of their tree parent.
    The result depends only on the edge (u, v) and on the relative offset of v
    to u. It is therefore computed once per edge in a canonical frame, stored
    in an edge cache, and re-positioned at splice time by a rotary shift,
    so that no transformer layer runs for context tokens at query time.

    layout = "seq"   : blocks back to back (positions like the text baseline);
                       canonical frame = child directly after parent. Exact when
                       the parent immediately precedes the child, approximate
                       otherwise (relative offset differs).
    layout = "depth" : block at graph depth d starts at position d*F (siblings
                       share positions). Child is always F after its parent, so
                       the cached anchors are EXACT for every query.
    """

    def __init__(self, model, pool, G, layout="seq", frame=24, k_anchor=2):
        super().__init__(model, pool, G)
        self.layout, self.F, self.k = layout, frame, k_anchor
        self.edge_cache = {}
        self.edge_hits = self.edge_misses = 0
        self.edge_build_flops = 0

    # ---- layout ----------------------------------------------------------------
    def splice_layout(self, q: Query):
        parent, depth = tree_parents(q)
        Ks = [[] for _ in range(self.m.L)]
        Vs = [[] for _ in range(self.m.L)]
        ids, spans, block_of, pos, off = [], [], [], [], 0
        for bi, n in enumerate(q.nodes):
            b = self.pool.get(n)
            base = depth[n] * self.F if self.layout == "depth" else off
            for l in range(self.m.L):
                Ks[l].append(self.m.rope_shift(b.K[l], base))
                Vs[l].append(b.V[l])
            ids.append(b.ids)
            pos.append(base + np.arange(b.n))
            spans.append((off, off + b.n))
            block_of += [bi] * b.n
            off += b.n
        ctx = SplicedContext(q.nodes, np.concatenate(ids), np.concatenate(pos),
                             [np.concatenate(k, 1) for k in Ks],
                             [np.concatenate(v, 1) for v in Vs], spans, np.array(block_of))
        return ctx, parent, depth

    # ---- one edge: re-bind child anchors against the raw parent block ----------
    def _rebind_edge(self, u, v, pu, pv):
        """pu / pv = start positions of parent / child. Returns anchor K, V."""
        bu, bv = self.pool.get(u), self.pool.get(v)
        K = [np.concatenate([self.m.rope_shift(bu.K[l], pu),
                             self.m.rope_shift(bv.K[l], pv)], 1).copy() for l in range(self.m.L)]
        V = [np.concatenate([bu.V[l], bv.V[l]], 1).copy() for l in range(self.m.L)]
        k = min(self.k, bv.n)
        rows = bu.n + np.arange(k)
        M = np.zeros((k, bu.n + bv.n), dtype=bool)
        for r in range(k):
            M[r, : bu.n] = True
            M[r, bu.n: bu.n + r + 1] = True
        self.m.recompute(bv.ids[:k], pv + np.arange(k), rows, K, V, M)
        return [K[l][:, rows].copy() for l in range(self.m.L)], \
               [V[l][:, rows].copy() for l in range(self.m.L)]

    def _canonical_gap(self, u):
        return self.F if self.layout == "depth" else self.pool.get(u).n

    def _edge_entry(self, u, v):
        key = (u, v, self.layout)
        if key in self.edge_cache:
            self.edge_hits += 1
            return self.edge_cache[key]
        self.edge_misses += 1
        f0 = self.m.flops.total
        entry = self._rebind_edge(u, v, 0, self._canonical_gap(u))
        self.edge_build_flops += self.m.flops.total - f0
        self.edge_cache[key] = entry
        return entry

    def rebind(self, ctx, parent, mode):
        idx = {n: i for i, n in enumerate(ctx.nodes)}
        n_written = 0
        for bi, v in enumerate(ctx.nodes):
            if v not in parent:
                continue
            u = parent[v]
            s = ctx.spans[bi][0]
            pv = int(ctx.pos[s])
            pu = int(ctx.pos[ctx.spans[idx[u]][0]])
            if mode == "online":                  # computed now, at true positions
                Ka, Va = self._rebind_edge(u, v, pu, pv)
            else:                                 # cached, canonical frame -> rotate
                Kc, Va = self._edge_entry(u, v)
                Ka = [self.m.rope_shift(k, pv - self._canonical_gap(u)) for k in Kc]
            k = Ka[0].shape[1]
            for l in range(self.m.L):
                ctx.Ks[l][:, s:s + k] = Ka[l]
                ctx.Vs[l][:, s:s + k] = Va[l]
            n_written += k
        return n_written

    def answer_edge(self, q: Query, vocab, mode="edge_cache"):
        """mode: 'none' | 'online' (re-bind now) | 'edge_cache' (reuse per-edge anchors)."""
        f0, t0 = self.m.flops.total, time.perf_counter()
        ctx, parent, depth = self.splice_layout(q)
        n = self.rebind(ctx, parent, mode) if mode != "none" else 0
        qids = vocab.encode(q.text)
        qstart = int(ctx.pos.max()) + 1
        h, logits, _ = self.m.forward(qids, qstart + np.arange(len(qids)),
                                      past=list(zip(ctx.Ks, ctx.Vs)))
        return dict(hidden=h, logits=logits, ctx=ctx, n_recomputed=n,
                    flops=self.m.flops.total - f0, seconds=time.perf_counter() - t0,
                    ctx_tokens=len(ctx.ids), q_tokens=len(qids), positional_span=qstart)
