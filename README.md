# Compositional Topological KV-Cache Splicing for Graph-Augmented LLMs

College patent project prototype. CPU-only reference implementation (NumPy + NetworkX).

## Files
- `topo_kv_splice.py`: core library (KG + retrieval, mini RoPE transformer, KV block pool, splicer,
  graph attention mask, anchor re-binding, edge-keyed anchor cache, GraphRAG and SubGCache baselines).
- `TopoKV_Splice_Demo.ipynb`: all experiments plus draft claims (pre-executed, outputs embedded).
- `figures/`: PNG of every plot.

## How to run (Windows / macOS / Linux)
1. Install Python 3.9 or newer (python.org; on Windows tick "Add Python to PATH").
2. Unzip `topo_kv_splice.zip` and open a terminal in the `topo_kv_splice` folder.
3. Optional, recommended: create a virtual environment
   - Windows: `python -m venv venv` then `venv\Scripts\activate`
   - macOS/Linux: `python3 -m venv venv` then `source venv/bin/activate`
4. `pip install numpy networkx matplotlib jupyter`
5. `jupyter notebook TopoKV_Splice_Demo.ipynb`, then Kernel > Restart & Run All (about 3 minutes).

Google Colab instead: upload `TopoKV_Splice_Demo.ipynb` and `topo_kv_splice.py` (Files panel), then Runtime > Run all.
VS Code: open the folder, open the notebook, choose the Python interpreter, Run All.

Quick check without Jupyter:
```bash
python -c "from topo_kv_splice import *; G=build_kg(); v=Vocab(G); m=MiniDecoder(len(v)); p=KVBlockPool(m,v,G).build_all(); q=make_query(G,'3hop','S00'); print(fidelity(GraphRAGBaseline(m,v,G).answer(q), EdgeAnchorSplicer(m,p,G,k_anchor=3).answer_edge(q,v)))"
```

## Inventive elements
E1 node-level position-independent KV blocks · E2 RoPE re-alignment splice (exact) · E3 topology-ordered layout ·
E4 graph-structured attention mask · E5 anchor re-binding · E6 pool eviction (with ablation) ·
**E7 edge-keyed anchor cache (lead claim)** · E8 incremental KG updates.

## Scope
The transformer is randomly initialised, so results validate cost, cache reuse, exactness and numerical closeness to
full prefill, not answer accuracy. For accuracy, port `MiniDecoder` to a HuggingFace model and evaluate on MetaQA / WebQSP / CWQ.
