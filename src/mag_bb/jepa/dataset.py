"""PyTorch dataset dla par (obs_t, obs_{t+k})."""
from __future__ import annotations

import random
import time
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch.utils.data import Dataset

from mag_bb.jepa.progress import log


def _build_index(
    paths: list[Path],
    *,
    ks: set[int] | None,
) -> list[tuple[int, int]]:
    index: list[tuple[int, int]] = []
    for shard_idx, path in enumerate(paths):
        meta = torch.load(path, weights_only=False)
        k_tensor = meta["k"]
        for row in range(len(k_tensor)):
            if ks is not None and int(k_tensor[row]) not in ks:
                continue
            index.append((shard_idx, row))
        del meta
    return index


def _iter_shard_paths(paths: Iterable[Path | str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            out.extend(sorted(p.glob("*.pt")))
        elif p.is_file():
            out.append(p)
    return out


def filter_shard_paths(
    shards: Sequence[Path],
    *,
    exclude_substr: Sequence[str] | None = None,
    only_substr: str | None = None,
) -> list[Path]:
    out = list(shards)
    if only_substr:
        out = [p for p in out if only_substr in p.name]
    if exclude_substr:
        banned = tuple(exclude_substr)
        out = [p for p in out if not any(b in p.name for b in banned)]
    return out


def split_shard_paths(
    paths: Sequence[Path | str],
    *,
    val_fraction: float = 0.1,
    seed: int = 0,
    exclude_substr: Sequence[str] | None = None,
) -> tuple[list[Path], list[Path]]:
    """Podział train/val po plikach shard (bez wycieku między krokami tego samego meczu)."""
    shards = filter_shard_paths(_iter_shard_paths(paths), exclude_substr=exclude_substr)
    if len(shards) < 2:
        raise ValueError("Potrzeba co najmniej 2 shardy do podziału train/val.")
    rng = random.Random(seed)
    shuffled = shards.copy()
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_fraction))
    val = shuffled[:n_val]
    train = shuffled[n_val:]
    if not train:
        train, val = val, train
    return train, val


def select_shards(
    shards: list[Path],
    max_shards: int | None,
    *,
    prefer_substr: str | None = None,
) -> list[Path]:
    if max_shards is None or len(shards) <= max_shards:
        return shards
    if prefer_substr:
        preferred = [p for p in shards if prefer_substr in p.name]
        other = [p for p in shards if prefer_substr not in p.name]
        preferred.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        other.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        chosen = (preferred + other)[:max_shards]
        log(
            f"Ograniczono do {len(chosen)} shardów "
            f"(prefer={prefer_substr}: {sum(1 for p in chosen if prefer_substr in p.name)})"
        )
        return chosen
    chosen = sorted(shards, key=lambda p: p.stat().st_mtime, reverse=True)[:max_shards]
    log(f"Ograniczono do {len(chosen)} najnowszych shardów")
    return chosen


def select_balanced_shards(
    shards: list[Path],
    max_shards: int,
    balance_substrs: Sequence[str],
    *,
    seed: int = 0,
) -> list[Path]:
    """Równy udział shardów z każdej grupy (dopasowanie po fragmencie nazwy pliku)."""
    if max_shards <= 0 or len(shards) <= max_shards:
        return shards
    if not balance_substrs:
        return select_shards(shards, max_shards)

    pools: dict[str, list[Path]] = {sub: [] for sub in balance_substrs}
    for p in shards:
        for sub in balance_substrs:
            if sub in p.name:
                pools[sub].append(p)
                break

    per = max_shards // len(balance_substrs)
    extra = max_shards % len(balance_substrs)
    chosen: list[Path] = []
    for i, sub in enumerate(balance_substrs):
        pool = sorted(pools[sub], key=lambda p: p.stat().st_mtime, reverse=True)
        n = per + (1 if i < extra else 0)
        chosen.extend(pool[:n])

    if len(chosen) < max_shards:
        used = set(chosen)
        rest = sorted(
            [p for p in shards if p not in used],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        chosen.extend(rest[: max_shards - len(chosen)])

    counts = {sub: sum(1 for p in chosen if sub in p.name) for sub in balance_substrs}
    log(
        f"Zbalansowano shardy: max={max_shards}  "
        + "  ".join(f"{sub}={counts[sub]}" for sub in balance_substrs)
    )
    return chosen[:max_shards]


class MaterializedJepaDataset(Dataset):
    """Podzbiór próbek w RAM — szybki trening na CPU (bez przeładowywania shardów co batch)."""

    def __init__(
        self,
        paths: Sequence[Path | str],
        *,
        ks: Sequence[int] | None = None,
        max_samples: int = 8000,
        seed: int = 0,
        verbose: bool = True,
    ):
        self.paths = _iter_shard_paths(paths) if paths else []
        if not self.paths:
            raise FileNotFoundError(f"Brak shardów .pt w {paths!r}")

        ks_set = None if ks is None else {int(k) for k in ks}
        if verbose:
            log(f"Materializacja do {max_samples} próbek z {len(self.paths)} shardów...")
        t0 = time.monotonic()

        index = _build_index(self.paths, ks=ks_set)
        if not index:
            raise ValueError("Po filtrze ks brak próbek w datasetcie.")

        rng = random.Random(seed)
        if len(index) > max_samples:
            index = rng.sample(index, max_samples)

        by_shard: dict[int, list[int]] = defaultdict(list)
        for shard_idx, row in index:
            by_shard[shard_idx].append(row)

        sp_t, nsp_t, sp_tk, nsp_tk = [], [], [], []
        for shard_idx in sorted(by_shard):
            rows = by_shard[shard_idx]
            shard = torch.load(self.paths[shard_idx], weights_only=False)
            for row in rows:
                sp_t.append(shard["spatial_t"][row].to(torch.float16))
                nsp_t.append(shard["non_spatial_t"][row].to(torch.float16))
                sp_tk.append(shard["spatial_tk"][row].to(torch.float16))
                nsp_tk.append(shard["non_spatial_tk"][row].to(torch.float16))
            del shard

        self.spatial_t = torch.stack(sp_t)
        self.non_spatial_t = torch.stack(nsp_t)
        self.spatial_tk = torch.stack(sp_tk)
        self.non_spatial_tk = torch.stack(nsp_tk)

        if verbose:
            log(
                f"Materializacja gotowa: {len(self)} próbek "
                f"({time.monotonic() - t0:.1f}s, ~{self._ram_mb():.0f} MB)"
            )

    def _ram_mb(self) -> float:
        nbytes = sum(t.numel() * t.element_size() for t in (
            self.spatial_t, self.non_spatial_t, self.spatial_tk, self.non_spatial_tk,
        ))
        return nbytes / (1024 * 1024)

    def __len__(self) -> int:
        return self.spatial_t.shape[0]

    def __getitem__(self, idx: int):
        return (
            self.spatial_t[idx].float(),
            self.non_spatial_t[idx].float(),
            self.spatial_tk[idx].float(),
            self.non_spatial_tk[idx].float(),
        )

    @property
    def num_shards(self) -> int:
        return len(self.paths)


class JepaTransitionDataset(Dataset):
    """Lazy-load shardów — indeks w RAM, tensory ładowane on-demand (LRU cache)."""

    def __init__(
        self,
        paths: Sequence[Path | str],
        *,
        ks: Sequence[int] | None = None,
        verbose: bool = True,
        cache_shards: int = 4,
    ):
        self.paths = _iter_shard_paths(paths) if paths else []
        if not self.paths:
            raise FileNotFoundError(f"Brak shardów .pt w {paths!r}")

        self.ks = None if ks is None else {int(k) for k in ks}
        self._cache_shards = max(1, cache_shards)
        self._shard_cache: OrderedDict[int, dict] = OrderedDict()

        if verbose:
            log(f"Indeksowanie {len(self.paths)} shardów z {paths!r}...")
        t0 = time.monotonic()

        self._index = _build_index(self.paths, ks=self.ks)

        if verbose:
            log(
                f"Dataset gotowy: {len(self._index)} próbek z {len(self.paths)} shardów "
                f"({time.monotonic() - t0:.1f}s)"
            )

        if not self._index:
            raise ValueError("Po filtrze ks brak próbek w datasetcie.")

    def _load_shard(self, shard_idx: int) -> dict:
        if shard_idx in self._shard_cache:
            self._shard_cache.move_to_end(shard_idx)
            return self._shard_cache[shard_idx]

        shard = torch.load(self.paths[shard_idx], weights_only=False)
        self._shard_cache[shard_idx] = shard
        if len(self._shard_cache) > self._cache_shards:
            self._shard_cache.popitem(last=False)
        return shard

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int):
        shard_idx, row = self._index[idx]
        shard = self._load_shard(shard_idx)
        return (
            shard["spatial_t"][row].float(),
            shard["non_spatial_t"][row].float(),
            shard["spatial_tk"][row].float(),
            shard["non_spatial_tk"][row].float(),
        )

    @property
    def num_shards(self) -> int:
        return len(self.paths)
