from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Episode:
    seed: int
    episode_id: int
    known_classes: tuple[int, ...]
    unknown_classes: tuple[int, ...]
    support_idx: np.ndarray
    support_y: np.ndarray
    query_idx: np.ndarray
    query_y: np.ndarray
    unknown_idx: np.ndarray
    unknown_y: np.ndarray


def sample_open_set_episode(
    y: np.ndarray,
    id_classes: list[int],
    ood_classes: list[int],
    ways: int,
    shots: int,
    known_query_per_class: int,
    unknown_query: int,
    seed: int,
    episode_id: int,
) -> Episode:
    rng = np.random.default_rng(seed * 1_000_003 + episode_id)
    if ways > len(id_classes):
        raise ValueError("ways exceeds available ID classes")
    known = tuple(int(c) for c in rng.choice(id_classes, size=ways, replace=False))
    unknown = tuple(int(c) for c in ood_classes)

    support_idx = []
    support_y = []
    query_idx = []
    query_y = []
    for local, cls in enumerate(known):
        pool = np.flatnonzero(y == cls)
        need = shots + known_query_per_class
        if len(pool) < need:
            raise ValueError(f"class {cls} has {len(pool)} samples, need {need}")
        chosen = rng.choice(pool, size=need, replace=False)
        support_idx.extend(chosen[:shots])
        support_y.extend([local] * shots)
        query_idx.extend(chosen[shots:])
        query_y.extend([local] * known_query_per_class)

    ood_pool = np.flatnonzero(np.isin(y, np.array(unknown)))
    replace = len(ood_pool) < unknown_query
    unknown_idx = rng.choice(ood_pool, size=unknown_query, replace=replace)
    unknown_y = np.full(unknown_query, -1, dtype=int)

    return Episode(
        seed=seed,
        episode_id=episode_id,
        known_classes=known,
        unknown_classes=unknown,
        support_idx=np.array(support_idx, dtype=int),
        support_y=np.array(support_y, dtype=int),
        query_idx=np.array(query_idx, dtype=int),
        query_y=np.array(query_y, dtype=int),
        unknown_idx=np.array(unknown_idx, dtype=int),
        unknown_y=unknown_y,
    )


def build_episode_list(
    y: np.ndarray,
    id_classes: list[int],
    ood_classes: list[int],
    ways: int,
    shots: int,
    known_query_per_class: int,
    unknown_query: int,
    episodes: int,
    seed: int,
) -> list[Episode]:
    return [
        sample_open_set_episode(
            y=y,
            id_classes=id_classes,
            ood_classes=ood_classes,
            ways=ways,
            shots=shots,
            known_query_per_class=known_query_per_class,
            unknown_query=unknown_query,
            seed=seed,
            episode_id=i,
        )
        for i in range(episodes)
    ]

