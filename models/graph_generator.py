"""
Generate and manipulate domain-grounded dependency graphs for supply chain attack analysis.
"""

from typing import Dict, List, Optional, Tuple
import networkx as nx
import numpy as np
import torch

from data.graph_loaders import GraphData


ATTACK_TYPES = (
    "compromised_maintainer",
    "typosquatting",
    "dependency_confusion",
    "transitive_injection",
)


class DependencyGraph:
    """Represent and manipulate attributed package dependency graphs."""

    def __init__(self, num_nodes: int = 100, num_features: int = 24):
        self.graph = nx.DiGraph()
        self.num_nodes = num_nodes
        self.num_features = num_features
        self.node_features: Dict[int, np.ndarray] = {}
        self.node_labels: Dict[int, int] = {}
        self.node_attack_types: Dict[int, str] = {}

    def add_package(
        self,
        package_id: int,
        name: str,
        version: str,
        features: Optional[np.ndarray] = None,
        is_malicious: bool = False,
        attack_type: str = "none",
    ):
        """Add a package node with 24-dim domain-grounded metadata/code features."""
        self.graph.add_node(package_id, name=name, version=version)

        if features is None:
            features = self._sample_benign_features()

        self.node_features[package_id] = np.asarray(features, dtype=np.float32)
        self.node_labels[package_id] = 1 if is_malicious else 0
        self.node_attack_types[package_id] = attack_type if is_malicious else "none"

    def _sample_benign_features(self, popularity: float = 0.3) -> np.ndarray:
        """Sample realistic benign package features (24-dim)."""
        f = np.zeros(self.num_features, dtype=np.float32)
        f[0] = np.clip(np.random.normal(0.35 + 0.4 * popularity, 0.15), 0.0, 1.0)  # log_downloads
        f[1] = np.clip(np.random.normal(0.2 + 0.3 * popularity, 0.12), 0.05, 1.0)  # maintainer_count
        f[2] = np.clip(np.random.normal(0.55 + 0.3 * popularity, 0.2), 0.02, 1.0)  # account_age
        f[3] = np.clip(np.random.exponential(0.15), 0.0, 1.0)                      # days_since_release
        f[4] = np.clip(np.random.exponential(0.08), 0.0, 1.0)                      # version_major_jump
        f[5] = np.clip(np.random.exponential(0.12), 0.0, 1.0)                      # version_minor_jump
        f[6] = 1.0 if np.random.random() < 0.06 else 0.0                           # has_install_script
        f[7] = 1.0 if np.random.random() < 0.02 else 0.0                           # has_preinstall_script
        f[8] = np.clip(np.random.beta(1.5, 8.0), 0.0, 1.0)                         # network_api_calls
        f[9] = np.clip(np.random.beta(1.2, 10.0), 0.0, 1.0)                        # subprocess_api_calls
        f[10] = np.clip(np.random.beta(1.5, 8.0), 0.0, 1.0)                        # fs_write_calls
        f[11] = np.clip(np.random.beta(1.1, 12.0), 0.0, 1.0)                       # eval_dynamic_exec
        f[12] = np.clip(np.random.normal(0.42, 0.08), 0.1, 0.95)                   # code_entropy
        f[13] = np.clip(np.random.beta(1.0, 15.0), 0.0, 1.0)                       # obfuscated_string_ratio
        f[16] = np.clip(np.random.beta(1.0, 12.0) * 0.4, 0.0, 1.0)                 # name_typosquat_sim
        f[17] = 1.0 if np.random.random() < 0.08 else 0.0                          # is_scoped_internal_like
        f[18] = 1.0 if np.random.random() < 0.04 else 0.0                          # maintainer_changed_recently
        f[19] = np.clip(np.random.beta(1.2, 8.0), 0.0, 1.0)                        # release_burst_score
        f[20] = 1.0 if np.random.random() < (0.75 + 0.2 * popularity) else 0.0     # has_source_repo
        f[21] = 1.0 if np.random.random() < 0.90 else 0.0                          # license_present
        f[22] = np.clip(np.random.normal(0.45 + 0.3 * popularity, 0.2), 0.0, 1.0)  # readme_length
        f[23] = 0.0                                                                # osv_known_vuln_flag
        return f

    def add_dependency(self, from_pkg: int, to_pkg: int, version_constraint: str = "*"):
        """Add directed dependency edge (from_pkg depends on to_pkg)."""
        self.graph.add_edge(from_pkg, to_pkg, constraint=version_constraint)

    def sync_topology_features(self):
        """Update degree-based feature slots (14: out_degree, 15: in_degree) from graph."""
        for nid in self.graph.nodes():
            if nid in self.node_features:
                out_deg = self.graph.out_degree(nid)
                in_deg = self.graph.in_degree(nid)
                self.node_features[nid][14] = min(out_deg, 50) / 20.0
                self.node_features[nid][15] = min(in_deg, 100) / 25.0

    def get_torch_geometric_data(self, graph_label: Optional[int] = None, attack_type: str = "none", timestamp: float = 0.0) -> GraphData:
        """Convert to GraphData (PyTorch & PyG compatible)."""
        self.sync_topology_features()
        node_ids = sorted(self.graph.nodes())
        id_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}

        x = torch.tensor(
            np.array([self.node_features.get(nid, np.zeros(self.num_features, dtype=np.float32)) for nid in node_ids]),
            dtype=torch.float32,
        )

        edges = [[id_to_idx[u], id_to_idx[v]] for u, v in self.graph.edges()]
        if edges:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)

        y = torch.tensor([self.node_labels.get(nid, 0) for nid in node_ids], dtype=torch.long)
        if graph_label is None:
            graph_label = int(y.max().item() > 0) if y.numel() > 0 else 0

        return GraphData(
            x=x,
            edge_index=edge_index,
            y=y,
            graph_label=torch.tensor(graph_label, dtype=torch.long),
            attack_type=attack_type,
            node_attack_types=[self.node_attack_types.get(nid, "none") for nid in node_ids],
            timestamp=timestamp,
        )

    def _apply_attack_profile(self, pkg_id: int, attack_type: str):
        """Mutate package features according to a realistic supply chain attack profile."""
        f = self.node_features[pkg_id].copy()
        if attack_type == "compromised_maintainer":
            # Existing popular package hijacked: maintainer change + install hook + obfuscated payload
            f[6] = 1.0 if np.random.random() < 0.80 else 0.0
            f[7] = 1.0 if np.random.random() < 0.55 else 0.0
            f[8] = np.clip(f[8] + np.random.uniform(0.30, 0.55), 0.0, 1.0)
            f[9] = np.clip(f[9] + np.random.uniform(0.25, 0.50), 0.0, 1.0)
            f[11] = np.clip(f[11] + np.random.uniform(0.25, 0.50), 0.0, 1.0)
            f[12] = np.clip(f[12] + np.random.uniform(0.18, 0.35), 0.0, 1.0)
            f[13] = np.clip(f[13] + np.random.uniform(0.30, 0.60), 0.0, 1.0)
            f[18] = 1.0
            f[19] = np.clip(f[19] + np.random.uniform(0.35, 0.60), 0.0, 1.0)
        elif attack_type == "typosquatting":
            # New low-popularity package mimicking a popular name
            f[0] = np.clip(np.random.uniform(0.01, 0.15), 0.0, 1.0)
            f[1] = 0.1
            f[2] = np.clip(np.random.uniform(0.01, 0.08), 0.0, 1.0)
            f[6] = 1.0 if np.random.random() < 0.85 else 0.0
            f[8] = np.clip(np.random.uniform(0.45, 0.85), 0.0, 1.0)
            f[9] = np.clip(np.random.uniform(0.35, 0.75), 0.0, 1.0)
            f[16] = np.clip(np.random.uniform(0.70, 0.98), 0.0, 1.0)
            f[20] = 0.0 if np.random.random() < 0.75 else 1.0
            f[22] = np.clip(np.random.uniform(0.0, 0.2), 0.0, 1.0)
        elif attack_type == "dependency_confusion":
            # Public package squatting an internal scoped name with huge version jump
            f[0] = np.clip(np.random.uniform(0.02, 0.18), 0.0, 1.0)
            f[2] = np.clip(np.random.uniform(0.01, 0.10), 0.0, 1.0)
            f[4] = np.clip(np.random.uniform(0.65, 1.0), 0.0, 1.0)
            f[6] = 1.0 if np.random.random() < 0.90 else 0.0
            f[7] = 1.0 if np.random.random() < 0.70 else 0.0
            f[8] = np.clip(np.random.uniform(0.45, 0.85), 0.0, 1.0)
            f[17] = 1.0
            f[20] = 0.0
        elif attack_type == "transitive_injection":
            # Stealthy leaf/mid-tier payload: subtle local features, relies on transitive reach
            f[6] = 1.0 if np.random.random() < 0.50 else 0.0
            f[8] = np.clip(f[8] + np.random.uniform(0.18, 0.35), 0.0, 1.0)
            f[10] = np.clip(f[10] + np.random.uniform(0.15, 0.35), 0.0, 1.0)
            f[11] = np.clip(f[11] + np.random.uniform(0.15, 0.30), 0.0, 1.0)
            f[12] = np.clip(f[12] + np.random.uniform(0.10, 0.22), 0.0, 1.0)
            f[13] = np.clip(f[13] + np.random.uniform(0.15, 0.35), 0.0, 1.0)
            f[19] = np.clip(f[19] + np.random.uniform(0.20, 0.40), 0.0, 1.0)
        else:
            raise ValueError(f"Unknown attack type: {attack_type}")

        self.node_features[pkg_id] = f
        self.node_labels[pkg_id] = 1
        self.node_attack_types[pkg_id] = attack_type

    def simulate_supply_chain_attack(
        self,
        num_malicious: int = 2,
        attack_type: Optional[str] = None,
    ) -> Dict:
        """Inject a realistic supply chain attack into the dependency graph."""
        if attack_type is None:
            attack_type = str(np.random.choice(ATTACK_TYPES))

        nodes = list(self.graph.nodes())
        in_degrees = {n: self.graph.in_degree(n) for n in nodes}

        if attack_type == "compromised_maintainer":
            # Prefer packages with higher in-degree (popular dependencies)
            candidates = sorted(nodes, key=lambda n: in_degrees[n], reverse=True)[: max(5, len(nodes) // 3)]
        elif attack_type in ("typosquatting", "dependency_confusion"):
            # Prefer low in-degree / leaf packages
            candidates = sorted(nodes, key=lambda n: in_degrees[n])[: max(5, len(nodes) // 2)]
        else:
            # Transitive injection: mid-tier packages that have at least 1 dependent
            candidates = [n for n in nodes if in_degrees[n] >= 1] or nodes

        chosen = np.random.choice(candidates, size=min(num_malicious, len(candidates)), replace=False)
        affected_packages = set(chosen.tolist())

        for pkg_id in chosen:
            self._apply_attack_profile(int(pkg_id), attack_type)
            # Upstream compromise affects all downstream dependents (ancestors in dependency DAG)
            dependents = nx.ancestors(self.graph, int(pkg_id))
            affected_packages.update(dependents)

        return {
            "type": attack_type,
            "malicious_packages": chosen.tolist(),
            "affected_packages": affected_packages,
        }


def create_npm_style_graph(
    num_packages: int = 200,
    num_features: int = 24,
    seed: Optional[int] = None,
) -> DependencyGraph:
    """Create a realistic scale-free npm-style dependency graph (O(N * avg_deps))."""
    if seed is not None:
        np.random.seed(seed)

    graph = DependencyGraph(num_packages, num_features=num_features)

    # Create packages with power-law-like popularity
    for i in range(num_packages):
        popularity = float(np.clip(1.0 / (1.0 + np.sqrt(i + 1) * 0.25), 0.05, 1.0))
        features = graph._sample_benign_features(popularity=popularity)
        graph.add_package(i, f"package_{i}", f"{i % 5}.{i % 10}.{i % 15}", features=features)

    # Fast preferential attachment using a repeated-node pool (O(1) per edge)
    pool: List[int] = []
    for i in range(num_packages):
        if i > 0:
            num_deps = min(int(np.random.poisson(2.2)), i)
            if num_deps > 0:
                chosen = set()
                # Sample mostly from preferential pool, with small uniform exploration
                for _ in range(num_deps * 2):
                    if len(chosen) >= num_deps:
                        break
                    if pool and np.random.random() < 0.75:
                        dep = pool[np.random.randint(0, len(pool))]
                    else:
                        dep = int(np.random.randint(0, i))
                    if dep != i:
                        chosen.add(dep)
                for dep in chosen:
                    graph.add_dependency(i, dep)
                    pool.append(dep)
        pool.append(i)

    return graph


class SupplyChainDataset:
    """Dataset of attributed dependency graphs with realistic attack scenarios and timestamps."""

    def __init__(
        self,
        num_graphs: int = 120,
        avg_nodes: int = 60,
        attack_probability: float = 0.35,
        num_features: int = 24,
        seed: int = 42,
        allowed_attack_types: Optional[Tuple[str, ...]] = None,
    ):
        rng_state = np.random.get_state()
        np.random.seed(seed)

        self.graphs: List[GraphData] = []
        self.labels: List[int] = []
        self.attack_types: List[str] = []
        attack_pool = allowed_attack_types or ATTACK_TYPES

        for i in range(num_graphs):
            num_nodes = int(np.random.randint(max(20, avg_nodes // 2), max(30, avg_nodes * 2)))
            dep_graph = create_npm_style_graph(num_packages=num_nodes, num_features=num_features)

            timestamp = float(i) / max(1, num_graphs - 1)
            if np.random.random() < attack_probability:
                atk_type = str(np.random.choice(attack_pool))
                num_mal = int(np.random.randint(1, max(2, num_nodes // 20)))
                dep_graph.simulate_supply_chain_attack(num_malicious=num_mal, attack_type=atk_type)
                label = 1
            else:
                atk_type = "none"
                label = 0

            data = dep_graph.get_torch_geometric_data(
                graph_label=label,
                attack_type=atk_type,
                timestamp=timestamp,
            )
            self.graphs.append(data)
            self.labels.append(label)
            self.attack_types.append(atk_type)

        np.random.set_state(rng_state)

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int) -> GraphData:
        return self.graphs[idx]

    def temporal_split(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
    ) -> Tuple[List[GraphData], List[GraphData], List[GraphData]]:
        """Chronological split (train on earlier graphs, validate/test on later graphs)."""
        n = len(self.graphs)
        t_end = int(n * train_ratio)
        v_end = int(n * (train_ratio + val_ratio))
        return self.graphs[:t_end], self.graphs[t_end:v_end], self.graphs[v_end:]
