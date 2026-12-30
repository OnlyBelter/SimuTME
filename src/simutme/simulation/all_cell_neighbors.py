"""Bounded exact neighbor queries for uncapped SCT candidate pools."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import logging
import os
from time import perf_counter

import numpy as np
from scipy.sparse import issparse
from sklearn.metrics import euclidean_distances
from sklearn.utils.extmath import row_norms

from .sampling import balanced_quota_dataset_probs

logger = logging.getLogger(__name__)


def validate_cell_cap(value, sampling_method="n_neighbors",
                      neighbor_sampling_scheme="single_anchor", sep_by_patient=False):
    if value == "all":
        if sampling_method == "n_neighbors" and (
            sep_by_patient or neighbor_sampling_scheme != "single_anchor"
        ):
            raise ValueError(
                'max_cells_per_cell_type: "all" requires single_anchor '
                'neighbor sampling with sep_by_patient=False.'
            )
        return value
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError('max_cells_per_cell_type must be a positive integer or "all".')
    return int(value)


class AllCellNeighborSampler:
    """Keep all eligible IDs; query only sampled anchors in complete distance rows."""

    def __init__(self, expression, obs, parent_column, subtype_column,
                 selected_subtypes=None, working_memory_bytes=256 * 1024 ** 2,
                 cache_bytes=64 * 1024 ** 2, stratify_by_dataset="none",
                 stratify_min_quota=None, n_workers=None):
        if expression.shape[0] != len(obs) or not obs.index.is_unique:
            raise ValueError("Neighbor expression and unique observation rows must align.")
        if working_memory_bytes < 1 or cache_bytes < 0:
            raise ValueError("Working memory must be positive and cache memory nonnegative.")
        if stratify_by_dataset not in {"none", "balanced_quota", "balanced_quota_subsampled"}:
            raise ValueError(
                f"Invalid stratify_by_dataset={stratify_by_dataset!r}; "
                "expected 'none', 'balanced_quota', or 'balanced_quota_subsampled'."
            )
        if n_workers is None:
            resolved_workers = min(os.cpu_count() or 1, 16)
        else:
            if isinstance(n_workers, bool) or not isinstance(n_workers, (int, np.integer)) or n_workers < 1:
                raise ValueError("n_workers must be a positive integer or None.")
            resolved_workers = int(n_workers)
        self.expression = expression
        self.obs = obs
        self.parent_column = parent_column
        self.subtype_column = subtype_column
        self.selected_subtypes = selected_subtypes or {}
        self.working_memory_bytes = working_memory_bytes
        self.cache_bytes = cache_bytes
        self.stratify_by_dataset = stratify_by_dataset
        self.stratify_min_quota = None if stratify_min_quota is None else int(stratify_min_quota)
        self.n_workers = resolved_workers
        self.cache = OrderedDict()
        self.column_groups = {}
        self.cache_size = 0
        self.pools = {}
        self.dataset_pools = {}
        self.dataset_quotas = {}
        self.active_key = None
        self.active_expression = self.active_norms = None
        self.stats = dict(queries=0, cache_hits=0, evictions=0, query_seconds=0.0,
                          pool_seconds=0.0, activation_seconds=0.0)

    def pool(self, column, label):
        key = (column, label)
        if key not in self.pools:
            started = perf_counter()
            if column not in self.obs:
                raise ValueError(f"Neighbor classification column {column!r} is absent.")
            if column not in self.column_groups:
                self.column_groups[column] = self.obs.groupby(column, observed=True).indices
            rows = self.column_groups[column].get(label, np.array([], dtype=np.int64))
            allowed = self.selected_subtypes.get(label)
            if column == self.parent_column and allowed is not None and allowed != "auto":
                if self.subtype_column not in self.obs:
                    raise ValueError("Subtype restriction requires the subtype column.")
                rows = rows[self.obs[self.subtype_column].iloc[rows].isin(allowed).to_numpy()]
            self.pools[key] = (rows, self.obs.index.to_numpy()[rows])
            self.dataset_pools[key] = None
            if (
                self.stratify_by_dataset in {"balanced_quota", "balanced_quota_subsampled"}
                and len(rows) > 0
                and "dataset_id" in self.obs.columns
            ):
                ds_groups = self.obs["dataset_id"].iloc[rows].groupby(
                    self.obs["dataset_id"].iloc[rows], observed=True
                ).indices
                ordered_ds = sorted(ds_groups.keys(), key=str)
                if len(ordered_ds) > 1:
                    ds_positions = tuple(
                        np.asarray(ds_groups[ds_id], dtype=np.int64) for ds_id in ordered_ds
                    )
                    ds_counts = np.array([len(pos) for pos in ds_positions], dtype=np.int64)
                    quota, ds_probs = balanced_quota_dataset_probs(
                        ds_counts, min_quota=self.stratify_min_quota
                    )
                    self.dataset_pools[key] = (ds_positions, ds_probs)
                    self.dataset_quotas[key] = int(quota)
                    if self.stratify_by_dataset == "balanced_quota_subsampled":
                        subsampled_size = int(np.minimum(ds_counts, quota).sum())
                        logger.info(
                            "All-cell balanced-quota subsampled %s: %d datasets, K=%d "
                            "(min_ds=%d, floor=%s, |P|=%d), drawing per-sample pool P "
                            "from all %d eligible cells.",
                            label, len(ordered_ds), quota, int(ds_counts.min()),
                            self.stratify_min_quota, subsampled_size, len(rows),
                        )
                    else:
                        logger.info(
                            "All-cell balanced-quota %s: %d datasets, K=%d (min_ds=%d, floor=%s), "
                            "sampling dynamically from all %d eligible cells.",
                            label, len(ordered_ds), quota, int(ds_counts.min()),
                            self.stratify_min_quota, len(rows),
                        )
            self.stats["pool_seconds"] += perf_counter() - started
            logger.info("All-cell neighbor pool %s: %d eligible cells (no cap).", label, len(rows))
        return self.pools[key]

    def _activate(self, key):
        if self.active_key != key:
            started = perf_counter()
            self.active_expression = self.active_norms = None
            rows, _ = self.pool(*key)
            values = self.expression[rows, :]
            if issparse(values):
                values = values.astype(np.float32, copy=False)
                finite = np.isfinite(values.data).all()
            else:
                values = np.asarray(values, dtype=np.float32)
                finite = np.isfinite(values).all()
            if not finite:
                raise ValueError("Neighbor expression contains non-finite values.")
            self.active_expression = values
            # Float64 norms avoid sklearn discarding float32 precomputed norms.
            self.active_norms = np.empty(len(rows), dtype=np.float64)
            norm_block = max(1, self.working_memory_bytes // max(1, values.shape[1] * 16))
            for start in range(0, len(rows), norm_block):
                stop = min(start + norm_block, len(rows))
                self.active_norms[start:stop] = row_norms(
                    values[start:stop].astype(np.float64), squared=True)
            self.active_key = key
            self.stats["activation_seconds"] += perf_counter() - started

    def _query_block(self, block, keep):
        distances = euclidean_distances(
            self.active_expression[block], self.active_expression,
            Y_norm_squared=self.active_norms, squared=True,
        ).astype(np.float32, copy=False)
        distances[np.arange(len(block)), block] = 0.0
        if not np.isfinite(distances).all():
            raise ValueError("Neighbor distances contain non-finite values.")
        block_results = []
        for anchor, distance in zip(block, distances):
            nearest = np.argpartition(distance, keep - 1)[:keep]
            nearest = nearest[np.argsort(distance[nearest])].astype(np.int32)
            block_results.append((int(anchor), nearest))
        return block_results

    def neighbors(self, key, anchors, n_base):
        rows, _ = self.pool(*key)
        count = len(rows)
        if not count:
            raise ValueError(f"No eligible cells for neighbor pool {key!r}.")
        anchors = np.asarray(anchors, dtype=np.int64)
        if (anchors < 0).any() or (anchors >= count).any():
            raise ValueError("Anchor index is outside its eligible pool.")
        keep = min(n_base, count)
        if keep < 1:
            raise ValueError("Neighbor count must be positive.")
        block_size = min(128, self.working_memory_bytes // (count * 32))
        if block_size < 1:
            raise ValueError("One full neighbor distance row exceeds the working-memory budget.")
        result = {}
        missing = []
        for anchor in dict.fromkeys(anchors.tolist()):
            cache_key = (*key, anchor)
            cached = self.cache.get(cache_key)
            if cached is not None and len(cached) >= keep:
                self.cache.move_to_end(cache_key)
                result[anchor] = cached[:keep]
                self.stats["cache_hits"] += 1
            else:
                missing.append(anchor)
        if missing:
            self._activate(key)
        started = perf_counter()
        blocks = [
            np.asarray(missing[start:start + block_size])
            for start in range(0, len(missing), block_size)
        ]
        if len(blocks) > 1 and count >= 1000 and self.n_workers > 1:
            with ThreadPoolExecutor(max_workers=min(self.n_workers, len(blocks))) as executor:
                block_outputs = list(executor.map(lambda b: self._query_block(b, keep), blocks))
        else:
            block_outputs = [self._query_block(b, keep) for b in blocks]
        for block_results in block_outputs:
            for anchor, nearest in block_results:
                result[anchor] = nearest
                # Account for key/container overhead as well as the numeric row.
                size = nearest.nbytes + 256
                if size <= self.cache_bytes:
                    cache_key = (*key, anchor)
                    if cache_key in self.cache:
                        old = self.cache.pop(cache_key)
                        self.cache_size -= old.nbytes + 256
                    while self.cache and self.cache_size + size > self.cache_bytes:
                        _, old = self.cache.popitem(last=False)
                        self.cache_size -= old.nbytes + 256
                        self.stats["evictions"] += 1
                    self.cache[cache_key] = nearest
                    self.cache_size += size
            self.stats["queries"] += len(block_results)
        self.stats["query_seconds"] += perf_counter() - started
        return [result[int(anchor)] for anchor in anchors]

    def _query_subsampled(self, pool_indices, anchor_pos, anchor, keep):
        if keep >= len(pool_indices):
            return pool_indices.astype(np.int64, copy=False)
        distances = euclidean_distances(
            self.active_expression[anchor:anchor + 1],
            self.active_expression[pool_indices],
            Y_norm_squared=self.active_norms[pool_indices],
            squared=True,
        ).astype(np.float32, copy=False)[0]
        distances[anchor_pos] = 0.0
        if not np.isfinite(distances).all():
            raise ValueError("Neighbor distances contain non-finite values.")
        nearest = np.argpartition(distances, keep - 1)[:keep]
        nearest = nearest[np.argsort(distances[nearest])]
        return pool_indices[nearest].astype(np.int64, copy=False)

    def sample(self, tasks, minimum_n_base=1, task_seeds=None):
        results = [None] * len(tasks)
        queries = {}
        subsampled_queries = {}
        for i, task in enumerate(tasks.itertuples(index=False)):
            if task.n_cell == 0:
                results[i] = ()
                continue
            key = (task.class_by, task.cell_type)
            _, ids = self.pool(*key)
            if len(ids) < minimum_n_base:
                raise ValueError(f"Insufficient eligible cells for {task.cell_type!r}.")
            if len(ids) <= task.n_cell:
                results[i] = tuple(sorted(ids))
            else:
                random = (
                    np.random if task_seeds is None
                    else np.random.RandomState(task_seeds[str(tasks.index[i])])
                )
                ds_info = self.dataset_pools.get(key)
                if self.stratify_by_dataset == "balanced_quota_subsampled" and ds_info is not None:
                    ds_positions, _ = ds_info
                    if self.stratify_min_quota is not None:
                        quota = self.dataset_quotas[key]
                    else:
                        quota = max(min(len(p) for p in ds_positions), 5 * int(task.n_cell))
                    if any(len(p) > quota for p in ds_positions):
                        pool_indices = np.concatenate([
                            p if len(p) <= quota
                            else p[random.choice(len(p), size=quota, replace=False)]
                            for p in ds_positions
                        ])
                        anchor_pos = int(random.randint(len(pool_indices)))
                        anchor = int(pool_indices[anchor_pos])
                        if task.n_cell == 1:
                            results[i] = (ids[anchor],)
                        else:
                            subsampled_queries.setdefault(key, []).append(
                                (i, pool_indices, anchor_pos, anchor, task.n_cell)
                            )
                        continue
                    anchor = int(random.randint(len(ids)))
                elif ds_info is not None:
                    ds_positions, ds_probs = ds_info
                    ds_idx = int(random.choice(len(ds_positions), p=ds_probs))
                    positions = ds_positions[ds_idx]
                    anchor = int(positions[int(random.randint(len(positions)))])
                else:
                    anchor = int(random.randint(len(ids)))
                if task.n_cell == 1:
                    results[i] = (ids[anchor],)
                else:
                    queries.setdefault(key, []).append((i, anchor, task.n_cell))
        for key, requests in queries.items():
            _, ids = self.pool(*key)
            max_keep = max(n_cell for _, _, n_cell in requests)
            nearest = self.neighbors(key, [anchor for _, anchor, _ in requests], max_keep)
            for (i, _, n_cell), indices in zip(requests, nearest):
                results[i] = tuple(sorted(ids[indices[:n_cell]]))
        for key, requests in subsampled_queries.items():
            _, ids = self.pool(*key)
            self._activate(key)
            max_pool_len = max(len(req[1]) for req in requests)
            if self.working_memory_bytes < max_pool_len * 32:
                raise ValueError("One subsampled neighbor distance row exceeds the working-memory budget.")
            started = perf_counter()
            if len(requests) > 1 and self.n_workers > 1:
                with ThreadPoolExecutor(max_workers=min(self.n_workers, len(requests))) as executor:
                    outputs = list(executor.map(
                        lambda req: self._query_subsampled(req[1], req[2], req[3], req[4]),
                        requests,
                    ))
            else:
                outputs = [
                    self._query_subsampled(req[1], req[2], req[3], req[4])
                    for req in requests
                ]
            self.stats["queries"] += len(requests)
            self.stats["query_seconds"] += perf_counter() - started
            for (i, _, _, _, _), neighbor_indices in zip(requests, outputs):
                results[i] = tuple(sorted(ids[neighbor_indices]))
        return results
