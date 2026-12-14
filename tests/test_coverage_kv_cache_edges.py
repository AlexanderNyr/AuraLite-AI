"""Cache bookkeeping and invalid-reset conditions for the native KV store."""
from __future__ import annotations

import pytest
import torch

from auralite.engine.kv_cache import KVCache


def test_empty_cache_bookkeeping_and_nonshrinking_truncate():
    cache = KVCache()
    assert len(cache) == 0 and cache.capacity == 0
    assert cache.bytes_per_token() == 0
    cache.append(torch.ones(1, 1, 2, 4), torch.ones(1, 1, 2, 4), start_pos=3)
    cache.truncate(cache.end)
    assert len(cache) == 2


def test_cache_rejects_storage_dtype_changes_without_reset():
    cache = KVCache()
    cache.append(torch.ones(1, 1, 1, 4), torch.ones(1, 1, 1, 4), start_pos=0)
    with pytest.raises(ValueError, match="dtype changed"):
        cache.append(torch.ones(1, 1, 1, 4, dtype=torch.float16),
                     torch.ones(1, 1, 1, 4, dtype=torch.float16), start_pos=1)


def test_sliding_window_cache_rejects_rollback_before_retained_history():
    cache = KVCache(window=4, slack=0)
    keys = torch.ones(1, 1, 8, 4)
    cache.append(keys, keys, start_pos=0)
    one = torch.ones(1, 1, 1, 4)
    cache.append(one, one, start_pos=8)
    cache._drop_front(5)
    with pytest.raises(ValueError, match="cannot roll the sliding-window cache back"):
        cache.truncate(6)
