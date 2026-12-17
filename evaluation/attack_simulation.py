"""
Attack simulation utilities for zero-day holdout splits and blast-radius analysis.
"""

from typing import List, Tuple
from models.graph_generator import ATTACK_TYPES, SupplyChainDataset
from data.graph_loaders import GraphData


def create_zero_day_split(
    held_out_attack: str = "transitive_injection",
    num_train_graphs: int = 100,
    num_test_graphs: int = 40,
    avg_nodes: int = 60,
    seed: int = 42,
) -> Tuple[List[GraphData], List[GraphData], List[GraphData]]:
    """
    Create a zero-day generalization split:
      - Train/Val contain only known attack types (excluding held_out_attack)
      - Test contains clean graphs + held_out_attack graphs.
    """
    known_attacks = tuple(a for a in ATTACK_TYPES if a != held_out_attack)
    train_val_ds = SupplyChainDataset(
        num_graphs=num_train_graphs,
        avg_nodes=avg_nodes,
        attack_probability=0.35,
        seed=seed,
        allowed_attack_types=known_attacks,
    )
    split = int(0.8 * len(train_val_ds))
    train_graphs = train_val_ds.graphs[:split]
    val_graphs = train_val_ds.graphs[split:]

    test_ds = SupplyChainDataset(
        num_graphs=num_test_graphs,
        avg_nodes=avg_nodes,
        attack_probability=0.40,
        seed=seed + 1000,
        allowed_attack_types=(held_out_attack,),
    )
    return train_graphs, val_graphs, test_ds.graphs
