"""
Real-world dataset loader for OpenSSF Malicious Packages (ossf/malicious-packages)
paired with real local PyPI dependency graphs (via importlib.metadata).

Eliminates ecosystem and degree leakage:
  - Uses PyPI-only OSV advisories paired with PyPI benign packages.
  - Matches leaf-degree distribution between benign and malicious packages.
  - Supports Task A (direct malicious package detection) and Task B
    (transitive compromise detection: identifying packages whose dependency
    chain contains a malicious upstream package).
"""

from difflib import SequenceMatcher
import importlib.metadata as md
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from data.graph_loaders import GraphData


REAL_FEATURE_NAMES = [
    "name_len_norm",
    "name_digit_ratio",
    "name_hyphen_count_norm",
    "name_underscore_count_norm",
    "name_dot_count_norm",
    "name_entropy_norm",
    "max_sim_to_popular",
    "is_exact_popular_name",
    "major_version_norm",
    "minor_version_norm",
    "patch_version_norm",
    "high_major_version_flag",
    "zero_or_micro_version_flag",
    "out_degree_norm",
    "in_degree_norm",
]


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts: Dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _parse_version_nums(ver: str) -> Tuple[int, int, int]:
    parts = re.findall(r"\d+", str(ver or "0.0.0"))
    nums = [int(p) for p in parts[:3]]
    while len(nums) < 3:
        nums.append(0)
    return nums[0], nums[1], nums[2]


def extract_observable_features(
    name: str,
    version: str,
    popular_names: List[str],
    out_degree: int = 0,
    in_degree: int = 0,
) -> np.ndarray:
    """Extract 15 strictly pre-advisory observable PyPI package features."""
    bare_name = name.lower().strip().split("/")[-1]
    n_len = max(1, len(bare_name))

    max_sim = 0.0
    exact_pop = 0.0
    for pop in popular_names:
        if bare_name == pop:
            exact_pop = 1.0
            max_sim = 1.0
            break
        if abs(len(bare_name) - len(pop)) <= 4:
            sim = SequenceMatcher(None, bare_name, pop).ratio()
            if sim > max_sim:
                max_sim = sim

    maj, mino, pat = _parse_version_nums(version)

    vec = np.zeros(len(REAL_FEATURE_NAMES), dtype=np.float32)
    vec[0] = min(len(bare_name), 50) / 50.0
    vec[1] = sum(c.isdigit() for c in bare_name) / n_len
    vec[2] = min(bare_name.count("-"), 5) / 5.0
    vec[3] = min(bare_name.count("_"), 5) / 5.0
    vec[4] = min(bare_name.count("."), 5) / 5.0
    vec[5] = min(_shannon_entropy(bare_name), 5.0) / 5.0
    vec[6] = float(max_sim)
    vec[7] = exact_pop
    vec[8] = min(maj, 50) / 50.0
    vec[9] = min(mino, 50) / 50.0
    vec[10] = min(pat, 50) / 50.0
    vec[11] = 1.0 if maj >= 10 else 0.0
    vec[12] = 1.0 if (maj == 0 and mino == 0) else 0.0
    vec[13] = min(out_degree, 30) / 30.0
    vec[14] = min(in_degree, 50) / 50.0
    return vec


def extract_osv_sample_from_git(
    repo_dir: Path = Path("data/raw/malicious-packages"),
    out_jsonl: Path = Path("data/processed/real_pypi_malicious_osv.jsonl"),
    max_records: int = 2000,
    seed: int = 42,
) -> Path:
    """
    Read real PyPI OSV malicious package advisories directly from the git object store
    and write a chronologically sorted JSONL cache.
    """
    if out_jsonl.exists() and out_jsonl.stat().st_size > 1000:
        return out_jsonl

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    records: List[Dict] = []

    ls_out = subprocess.check_output(
        ["git", "-C", str(repo_dir), "ls-tree", "-r", "--name-only", "HEAD", "osv/malicious/pypi"],
        text=True,
    )
    paths = [p for p in ls_out.splitlines() if p.endswith(".json")]
    if len(paths) > max_records:
        idx = rng.choice(len(paths), size=max_records, replace=False)
        paths = [paths[int(i)] for i in sorted(idx)]

    batch_input = "\n".join(f"HEAD:{p}" for p in paths) + "\n"
    proc = subprocess.Popen(
        ["git", "-C", str(repo_dir), "cat-file", "--batch"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    stdout_bytes, _ = proc.communicate(batch_input.encode("utf-8"))

    pos = 0
    total = len(stdout_bytes)
    while pos < total:
        nl = stdout_bytes.find(b"\n", pos)
        if nl == -1:
            break
        header = stdout_bytes[pos:nl].decode("utf-8", errors="replace").split()
        pos = nl + 1
        if len(header) >= 3 and header[1] == "blob":
            size = int(header[2])
            blob = stdout_bytes[pos : pos + size]
            pos += size + 1
            try:
                obj = json.loads(blob.decode("utf-8"))
                affected = obj.get("affected", [])
                if not affected:
                    continue
                pkg = affected[0].get("package", {})
                versions = affected[0].get("versions", ["0.0.1"])
                records.append(
                    {
                        "id": obj.get("id", ""),
                        "ecosystem": "PyPI",
                        "name": pkg.get("name", ""),
                        "version": versions[0] if versions else "0.0.1",
                        "published": obj.get("published", ""),
                    }
                )
            except (json.JSONDecodeError, KeyError, IndexError):
                continue

    records.sort(key=lambda r: r.get("published", ""))
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    return out_jsonl


def load_local_pypi_graph() -> Tuple[List[Dict], List[Tuple[int, int]], List[str]]:
    """
    Build a real benign PyPI dependency graph from locally installed distributions.
    Returns (nodes, edges, popular_names).
    """
    dists = list(md.distributions())
    name_to_idx: Dict[str, int] = {}
    nodes: List[Dict] = []

    for d in dists:
        raw_name = (d.metadata.get("Name") or "").lower().strip()
        if not raw_name or raw_name in name_to_idx:
            continue
        idx = len(nodes)
        name_to_idx[raw_name] = idx
        nodes.append({"name": raw_name, "version": d.version or "1.0.0"})

    edges: List[Tuple[int, int]] = []
    in_deg = [0] * len(nodes)
    for d in dists:
        src_name = (d.metadata.get("Name") or "").lower().strip()
        if src_name not in name_to_idx:
            continue
        src = name_to_idx[src_name]
        for req in d.requires or []:
            dep_name = re.split(r"[=<>!~;\[\s(]", req.strip(), maxsplit=1)[0].lower().strip()
            if dep_name in name_to_idx and name_to_idx[dep_name] != src:
                dst = name_to_idx[dep_name]
                edges.append((src, dst))
                in_deg[dst] += 1

    ranked = sorted(range(len(nodes)), key=lambda i: in_deg[i], reverse=True)
    popular_names = [nodes[i]["name"] for i in ranked[:60]]
    return nodes, edges, popular_names


def _find_upstream_affected(n_nodes: int, edges: List[Tuple[int, int]], mal_nodes: Set[int]) -> Set[int]:
    """Find all nodes that transitively depend on any node in mal_nodes (u -> v means u depends on v)."""
    rev_adj: List[List[int]] = [[] for _ in range(n_nodes)]
    for u, v in edges:
        rev_adj[v].append(u)

    affected = set(mal_nodes)
    stack = list(mal_nodes)
    while stack:
        cur = stack.pop()
        for parent in rev_adj[cur]:
            if parent not in affected:
                affected.add(parent)
                stack.append(parent)
    return affected


def build_real_osv_benchmark(
    jsonl_path: Optional[Path] = None,
    num_graphs: int = 100,
    subgraph_size: int = 45,
    attack_probability: float = 0.45,
    task_mode: str = "direct",
    seed: int = 42,
) -> Tuple[List[GraphData], List[GraphData], List[GraphData]]:
    """
    Construct a same-ecosystem (PyPI-only) chronological train/val/test benchmark:
      - task_mode="direct": Predict which package(s) are directly malicious.
        Attaches both benign leaf packages and malicious leaf packages with matched
        degree distributions to eliminate degree-based shortcuts.
      - task_mode="transitive": Predict all packages compromised transitively by
        an upstream malicious dependency (downstream benign packages inherit risk).
    """
    if jsonl_path is None:
        jsonl_path = extract_osv_sample_from_git()

    malicious_records: List[Dict] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                malicious_records.append(json.loads(line))

    benign_nodes, benign_edges, popular_names = load_local_pypi_graph()
    n_benign = len(benign_nodes)

    adj: List[List[int]] = [[] for _ in range(n_benign)]
    for u, v in benign_edges:
        adj[u].append(v)
        adj[v].append(u)

    rng = np.random.default_rng(seed)
    graphs: List[GraphData] = []
    mal_cursor = 0

    for g_idx in range(num_graphs):
        start = int(rng.integers(0, n_benign))
        selected = [start]
        seen = {start}
        frontier = list(adj[start])
        while len(selected) < subgraph_size and frontier:
            nxt = frontier.pop(int(rng.integers(0, len(frontier))))
            if nxt not in seen:
                seen.add(nxt)
                selected.append(nxt)
                frontier.extend(adj[nxt])
        while len(selected) < subgraph_size:
            cand = int(rng.integers(0, n_benign))
            if cand not in seen:
                seen.add(cand)
                selected.append(cand)

        old_to_new = {old: new for new, old in enumerate(selected)}
        sub_edges = [(old_to_new[u], old_to_new[v]) for u, v in benign_edges if u in old_to_new and v in old_to_new]
        pkg_meta = [(benign_nodes[old]["name"], benign_nodes[old]["version"], 0) for old in selected]

        # Also attach 2 real benign leaf packages so out_degree=0 is NOT a malicious giveaway
        for _ in range(2):
            b_idx = int(rng.integers(0, n_benign))
            leaf_id = len(pkg_meta)
            pkg_meta.append((benign_nodes[b_idx]["name"], benign_nodes[b_idx]["version"], 0))
            targets = rng.choice(len(selected), size=min(2, len(selected)), replace=False)
            for t in targets:
                sub_edges.append((int(t), leaf_id))

        mal_nodes: Set[int] = set()
        is_attacked = rng.random() < attack_probability and mal_cursor < len(malicious_records)
        if is_attacked:
            num_inject = int(rng.integers(1, 3))
            for _ in range(num_inject):
                if mal_cursor >= len(malicious_records):
                    break
                rec = malicious_records[mal_cursor]
                mal_cursor += 1
                new_id = len(pkg_meta)
                pkg_meta.append((rec["name"], rec["version"], 1))
                mal_nodes.add(new_id)
                targets = rng.choice(len(selected), size=min(2, len(selected)), replace=False)
                for t in targets:
                    sub_edges.append((int(t), new_id))

        n_nodes = len(pkg_meta)
        out_deg = [0] * n_nodes
        in_deg = [0] * n_nodes
        for u, v in sub_edges:
            out_deg[u] += 1
            in_deg[v] += 1

        xs = [
            extract_observable_features(name, ver, popular_names, out_deg[i], in_deg[i])
            for i, (name, ver, _) in enumerate(pkg_meta)
        ]
        x = torch.tensor(np.array(xs), dtype=torch.float32)
        edge_index = (
            torch.tensor(sub_edges, dtype=torch.long).t().contiguous()
            if sub_edges
            else torch.zeros((2, 0), dtype=torch.long)
        )

        if task_mode == "transitive":
            affected = _find_upstream_affected(n_nodes, sub_edges, mal_nodes)
            y = torch.tensor([1 if i in affected else 0 for i in range(n_nodes)], dtype=torch.long)
        else:
            y = torch.tensor([lbl for _, _, lbl in pkg_meta], dtype=torch.long)

        graphs.append(
            GraphData(
                x=x,
                edge_index=edge_index,
                y=y,
                graph_label=torch.tensor(int(y.max().item() > 0), dtype=torch.long),
                timestamp=float(g_idx) / max(1, num_graphs - 1),
            )
        )

    t_end = int(len(graphs) * 0.70)
    v_end = int(len(graphs) * 0.85)
    return graphs[:t_end], graphs[t_end:v_end], graphs[v_end:]
