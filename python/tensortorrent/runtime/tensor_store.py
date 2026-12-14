"""Parameter provisioning for region execution.

Two production stores exist:

``ResidentParameterStore``
    Parameters stay in host RAM inside the compiled module. Zero-copy, fastest,
    used whenever the weights fit the configured budget.

``StreamingParameterStore``
    Parameters live only in the on-disk model pack. When the native extension is
    loaded, :class:`NativeStreamingStore` owns positional reads, byte cache,
    shared in-flight loads, and prefetch. Python only tensorizes bytes at the
    materialization boundary and enforces the decoded-tensor RAM budget.

Both stores implement :class:`ParameterStore` so the runtime never branches on
storage strategy.
"""

from __future__ import annotations

import contextlib
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import torch

from tensortorrent.closed import CompressionKind, ParameterStoreKind
from tensortorrent.errors import MemoryCapacityError, StorageError
from tensortorrent.storage.native_pack import open_native_streaming_store
from tensortorrent.storage.pack import load_pack_manifest


class ParameterStore(ABC):
    """Supplies parameter/buffer tensors to regions on demand."""

    #: Whether :meth:`prefetch` can do anything useful. Resident stores set this to
    #: False so the executor does not build prefetch lists it will throw away.
    needs_prefetch = False

    @abstractmethod
    def acquire(self, name: str) -> torch.Tensor:
        """Return the tensor for ``name``, materializing it if necessary."""

    def release(self, names: tuple[str, ...]) -> None:
        """Signal that ``names`` are no longer needed by the caller."""
        return None

    def prefetch(self, names: tuple[str, ...]) -> None:
        """Optionally start asynchronous materialization of ``names``."""
        return None

    def begin_execution(self) -> None:
        """Reset per-call I/O interval accounting before a new ``run``."""
        return None

    def record_compute_intervals(self, intervals: Sequence[tuple[float, float]]) -> None:
        """Optional hook: attach region compute windows for I/O overlap accounting."""
        return None

    def stats(self) -> dict[str, Any]:
        return {}

    def close(self) -> None:
        return None


class ResidentParameterStore(ParameterStore):
    """Serves tensors already resident in host memory."""

    kind = ParameterStoreKind.RESIDENT

    def __init__(self, tensors: dict[str, torch.Tensor], *, pin_memory: bool = False) -> None:
        pinned_ok = False
        if pin_memory and torch.cuda.is_available():
            pinned: dict[str, torch.Tensor] = {}
            pinned_ok = True
            for name, tensor in tensors.items():
                if tensor.device.type == "cpu" and not tensor.is_pinned():
                    try:
                        pinned[name] = tensor.pin_memory()
                    except RuntimeError:
                        pinned[name] = tensor
                        pinned_ok = False
                else:
                    pinned[name] = tensor
            self._tensors = pinned
        else:
            self._tensors = tensors
        total = sum(t.numel() * t.element_size() for t in self._tensors.values())
        self._stats = {
            "kind": self.kind.value if isinstance(self.kind, ParameterStoreKind) else self.kind,
            "resident_bytes": total,
            "tensor_count": len(self._tensors),
            "pin_memory": pinned_ok,
        }

    def acquire(self, name: str) -> torch.Tensor:
        try:
            return self._tensors[name]
        except KeyError as exc:
            raise StorageError(f"Unknown parameter {name}") from exc

    def stats(self) -> dict[str, Any]:
        return self._stats


@dataclass
class _Block:
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: str
    checksum: str = ""
    compression: CompressionKind = CompressionKind.NONE
    logical_shape: tuple[int, ...] | None = None
    logical_dtype: str | None = None
    scale: float | None = None
    zero_point: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.compression, CompressionKind):
            raw = self.compression.value if isinstance(self.compression, Enum) else self.compression
            self.compression = CompressionKind(str(raw))


@dataclass(frozen=True)
class IoInterval:
    """One real ``os.pread`` window, timed with ``time.perf_counter``."""

    name: str
    start_s: float
    end_s: float
    nbytes: int

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping half-open time windows."""
    if not intervals:
        return []
    ordered = sorted((float(s), float(e)) for s, e in intervals if e > s)
    if not ordered:
        return []
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def intersect_interval_length(
    left: Sequence[tuple[float, float]],
    right: Sequence[tuple[float, float]],
) -> float:
    """Wall-clock seconds covered by both interval sets simultaneously."""
    a = merge_intervals(left)
    b = merge_intervals(right)
    total = 0.0
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


@dataclass
class StreamingStats:
    reads: int = 0
    bytes_read: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    prefetch_hits: int = 0
    prefetch_submitted: int = 0
    evictions: int = 0
    prefetch_dropped: int = 0
    peak_resident_bytes: int = 0
    resident_bytes: int = 0
    waits_for_prefetch: int = 0
    io_time_s: float = 0.0
    acquire_stall_s: float = 0.0
    io_overlapped_with_compute_s: float = 0.0
    exposed_io_s: float = 0.0
    duplicate_reads_avoided: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "reads": self.reads,
            "bytes_read": self.bytes_read,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "prefetch_hits": self.prefetch_hits,
            "prefetch_submitted": self.prefetch_submitted,
            "evictions": self.evictions,
            "prefetch_dropped": self.prefetch_dropped,
            "peak_resident_bytes": self.peak_resident_bytes,
            "resident_bytes": self.resident_bytes,
            "waits_for_prefetch": self.waits_for_prefetch,
            "io_time_s": self.io_time_s,
            "acquire_stall_s": self.acquire_stall_s,
            "io_overlapped_with_compute_s": self.io_overlapped_with_compute_s,
            "exposed_io_s": self.exposed_io_s,
            "duplicate_reads_avoided": self.duplicate_reads_avoided,
            **self.extra,
        }


class StreamingParameterStore(ParameterStore):
    """Reads parameter blocks from a model pack under an enforced RAM budget."""

    kind = ParameterStoreKind.STREAMING
    needs_prefetch = True

    def __init__(
        self,
        pack_path: Path,
        bindings: dict[str, str],
        *,
        budget_bytes: int,
        pin_memory: bool = False,
        io_workers: int = 2,
        queue_limit: int = 128,
    ) -> None:
        self._path = Path(pack_path)
        self._env_to_key = dict(bindings)
        self._budget = int(budget_bytes)
        self._pin_memory = pin_memory
        manifest = load_pack_manifest(self._path)
        self._blocks: dict[str, _Block] = {}
        by_logical = {entry["logical_id"]: entry for entry in manifest["tensors"]}
        for env_name, target in self._env_to_key.items():
            if target in self._blocks:
                continue
            entry = by_logical.get(target)
            if entry is None:
                raise StorageError(f"Model pack {self._path} has no block for {target}")
            self._blocks[target] = _Block(
                offset=int(entry["offset"]),
                nbytes=int(entry["nbytes"]),
                shape=tuple(int(x) for x in entry["stored_shape"]),
                dtype=str(entry["stored_dtype"]),
                checksum=str(entry.get("checksum", "")),
                compression=CompressionKind(str(entry.get("compression", CompressionKind.NONE))),
                logical_shape=tuple(int(x) for x in entry["logical_shape"])
                if entry.get("logical_shape") is not None
                else None,
                logical_dtype=str(entry["logical_dtype"]) if entry.get("logical_dtype") else None,
                scale=float(entry["scale"]) if entry.get("scale") is not None else None,
                zero_point=int(entry.get("zero_point", 0) or 0),
            )
            del env_name
        largest = max((b.nbytes for b in self._blocks.values()), default=0)
        if largest > self._budget:
            raise MemoryCapacityError(
                f"Streaming budget {self._budget} bytes cannot hold the largest parameter block "
                f"({largest} bytes). Raise ram_budget_bytes or shard the parameter."
            )
        # Native store owns the pack FD, byte cache, prefetch, and in-flight loads.
        self._native_store = open_native_streaming_store(
            self._path,
            manifest,
            capacity_bytes=self._budget,
            io_workers=io_workers,
            queue_limit=queue_limit,
        )
        if self._native_store is None:
            raise MemoryCapacityError(
                f"native streaming store unavailable for pack {self._path}; refuse Python pread fallback"
            )
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._cache_bufs: dict[str, bytearray] = {}
        self._pinned: dict[str, int] = {}
        self._staging: dict[str, int] = {}
        self._lock = threading.RLock()
        self._inflight: dict[str, threading.Event] = {}
        self._stats = StreamingStats()
        self._io_intervals: list[IoInterval] = []
        self._closed = False

    def _storage_key(self, name: str) -> str:
        """Map an environment value name to its unique pack/storage id."""
        try:
            return self._env_to_key[name]
        except KeyError as exc:
            raise StorageError(f"Unknown parameter {name}") from exc

    # ---- public API -------------------------------------------------
    def acquire(self, name: str) -> torch.Tensor:
        key = self._storage_key(name)
        stall_start = time.perf_counter()
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self._stats.cache_hits += 1
                self._stats.duplicate_reads_avoided += 1
                if key in self._pinned:
                    self._pinned[key] += 1
                else:
                    self._pinned[key] = 1
                return cached
            event = self._inflight.get(key)
            if event is not None:
                self._stats.waits_for_prefetch += 1
        if event is not None:
            event.wait()
            with self._lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._stats.prefetch_hits += 1
                    self._stats.duplicate_reads_avoided += 1
                    self._cache.move_to_end(key)
                    self._pinned[key] = self._pinned.get(key, 0) + 1
                    self._stats.acquire_stall_s += time.perf_counter() - stall_start
                    return cached
        tensor = self._load(key, count_miss=True)
        with self._lock:
            self._pinned[key] = self._pinned.get(key, 0) + 1
            self._stats.acquire_stall_s += time.perf_counter() - stall_start
            return tensor

    def release(self, names: tuple[str, ...]) -> None:
        with self._lock:
            for name in names:
                if name not in self._env_to_key:
                    continue
                key = self._env_to_key[name]
                remaining = self._pinned.get(key, 0) - 1
                if remaining <= 0:
                    self._pinned.pop(key, None)
                else:
                    self._pinned[key] = remaining
            self._evict_if_needed(0)

    def prefetch(self, names: tuple[str, ...]) -> None:
        keys: list[str] = []
        seen: set[str] = set()
        for name in names:
            if name not in self._env_to_key:
                continue
            key = self._env_to_key[name]
            if key in seen:
                continue
            seen.add(key)
            keys.append(key)
        if not keys:
            return
        # Native owns prefetch queue + byte cache. Python only tracks decoded tensors.
        with self._lock:
            if self._closed:
                return
            native_pending = [k for k in keys if k not in self._cache]
            self._stats.prefetch_submitted += len(native_pending)
        if native_pending and self._native_store is not None:
            self._native_store.prefetch(native_pending)

    def begin_execution(self) -> None:
        """Clear per-call I/O windows so overlap stats describe this ``run`` only."""
        with self._lock:
            self._io_intervals.clear()
            self._stats.io_overlapped_with_compute_s = 0.0
            self._stats.exposed_io_s = 0.0
            self._stats.extra.pop("io_interval_count", None)
            self._stats.extra.pop("compute_interval_count", None)
            # Native owns byte-cache pread timing; align its origin with wall clock.
            self._native_io_origin = time.perf_counter()
            if self._native_store is not None:
                self._native_store.reset_io_origin()

    def _io_windows_for_overlap(self) -> list[tuple[float, float]]:
        """Python acquire windows plus native prefetch/pread (authoritative).

        Skips a second native merge when :func:`_merge_native_streaming_io_intervals`
        already appended ``native_prefetch`` entries into ``_io_intervals``.
        """
        windows = [(iv.start_s, iv.end_s) for iv in self._io_intervals]
        if any(iv.name == "native_prefetch" for iv in self._io_intervals):
            return windows
        native = self._native_store
        origin = float(getattr(self, "_native_io_origin", 0.0) or 0.0)
        if native is not None and origin > 0.0:
            for start, end, _nbytes in native.io_intervals():
                windows.append((origin + float(start), origin + float(end)))
        return windows

    def record_compute_intervals(self, intervals: Sequence[tuple[float, float]]) -> None:
        """Score recorded ``pread`` windows against region compute intervals."""
        with self._lock:
            io_windows = self._io_windows_for_overlap()
            io_union = merge_intervals(io_windows)
            compute = merge_intervals(intervals)
            overlapped = intersect_interval_length(io_union, compute)
            io_wall = sum(end - start for start, end in io_union)
            # Authoritative I/O wall includes native prefetch preads. Acquire-path
            # ``io_time_s`` alone under-counts when hits skip host-timed reads.
            self._stats.io_time_s = max(float(self._stats.io_time_s), io_wall)
            self._stats.io_overlapped_with_compute_s = overlapped
            self._stats.exposed_io_s = max(0.0, io_wall - overlapped)
            self._stats.extra["io_interval_count"] = len(io_windows)
            self._stats.extra["compute_interval_count"] = len(compute)

    def io_intervals(self) -> tuple[IoInterval, ...]:
        with self._lock:
            return tuple(self._io_intervals)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self._stats.resident_bytes = self._resident_bytes()
            data = self._stats.as_dict()
        data.update(
            {
                "kind": self.kind.value if isinstance(self.kind, ParameterStoreKind) else self.kind,
                "budget_bytes": self._budget,
                "pack_path": str(self._path),
                "block_count": len(self._blocks),
                "total_pack_bytes": sum(b.nbytes for b in self._blocks.values()),
                "native_streaming": self._native_store is not None,
            }
        )
        if self._native_store is not None:
            native = dict(self._native_store.stats())
            data["native_store"] = native
            # Surface authoritative native I/O counters alongside Python tensor-cache stats.
            data["native_bytes_read"] = int(native.get("bytes_read", 0))
            data["native_prefetch_submitted"] = int(native.get("prefetch_submitted", 0))
            # Schedule Prefetch hits the Arc store directly — merge into public counters.
            data["prefetch_submitted"] = max(
                int(data.get("prefetch_submitted", 0)),
                int(native.get("prefetch_submitted", 0)),
            )
            data["prefetch_hits"] = max(
                int(data.get("prefetch_hits", 0)),
                int(native.get("prefetch_hits", 0)),
            )
            data["waits_for_prefetch"] = max(
                int(data.get("waits_for_prefetch", 0)),
                int(native.get("waits_for_prefetch", 0)),
            )
        return data

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for event in self._inflight.values():
                event.set()
            self._inflight.clear()
            self._staging.clear()
            self._cache.clear()
            self._cache_bufs.clear()
            if self._native_store is not None:
                self._native_store.close()
                self._native_store = None

    # ---- internals --------------------------------------------------
    def _load(self, name: str, *, count_miss: bool) -> torch.Tensor:
        """Materialize one parameter block via the native store into a host tensor.

        Budget reservation and decoded-tensor cache updates hold the store lock.
        Native I/O runs unlocked so concurrent acquires can proceed and overlap
        region compute on the caller thread.
        """
        block = self._blocks.get(name)
        if block is None:
            raise StorageError(f"Unknown streamed parameter {name}")
        wait_event: threading.Event | None = None
        owns_load = False
        with self._lock:
            if self._closed:
                raise StorageError("Streaming store is closed")
            cached = self._cache.get(name)
            if cached is not None:
                if count_miss:
                    self._stats.cache_hits += 1
                    self._stats.duplicate_reads_avoided += 1
                return cached
            if name in self._staging:
                wait_event = self._inflight.setdefault(name, threading.Event())
            else:
                self._evict_if_needed(block.nbytes)
                if self._resident_bytes() + block.nbytes > self._budget:
                    pinned = sum(self._blocks[n].nbytes for n in self._cache if self._pinned.get(n))
                    raise MemoryCapacityError(
                        f"Cannot stage {block.nbytes} bytes within a {self._budget} byte budget; "
                        f"{pinned} bytes are pinned by in-flight regions. "
                        "Increase ram_budget_bytes or reduce max_region_nodes."
                    )
                self._staging[name] = block.nbytes
                self._inflight.setdefault(name, threading.Event())
                owns_load = True
        if wait_event is not None:
            wait_event.wait()
            with self._lock:
                cached = self._cache.get(name)
                if cached is not None:
                    return cached
            raise StorageError(f"Failed to stage parameter {name}")
        native_store: Any | None = None
        native_acquired = False
        try:
            io_start = time.perf_counter()
            native_store = self._native_store
            if native_store is None:
                raise StorageError(f"native streaming store missing while loading {name}")
            native_before = dict(native_store.stats())
            pin = self._pin_memory and torch.cuda.is_available()
            if pin and block.compression == CompressionKind.NONE and hasattr(native_store, "read_into"):
                raw = torch.empty(block.nbytes, dtype=torch.uint8, device="cpu", pin_memory=True)
                native_store.read_into(name, raw.numpy())
            else:
                raw = native_store.acquire_bytes(name)
                native_acquired = True
            native_after = dict(native_store.stats())
            with self._lock:
                self._stats.extra["native_streaming_acquire"] = (
                    int(self._stats.extra.get("native_streaming_acquire", 0)) + 1
                )
                if count_miss:
                    if int(native_after.get("waits_for_prefetch", 0)) > int(native_before.get("waits_for_prefetch", 0)):
                        self._stats.waits_for_prefetch += 1
                        self._stats.prefetch_hits += 1
                        self._stats.duplicate_reads_avoided += 1
                    elif int(native_after.get("cache_hits", 0)) > int(native_before.get("cache_hits", 0)) or int(
                        native_after.get("prefetch_hits", 0)
                    ) > int(native_before.get("prefetch_hits", 0)):
                        self._stats.prefetch_hits += 1
                        self._stats.duplicate_reads_avoided += 1
                    else:
                        self._stats.cache_misses += 1
            io_end = time.perf_counter()
            dtype = getattr(torch, block.dtype, None)
            if dtype is None:
                raise StorageError(f"Unsupported stored dtype {block.dtype} for {name}")
            backing_buf: bytearray | None = None
            if isinstance(raw, torch.Tensor):
                tensor = raw.view(dtype).reshape(block.shape)
            else:
                backing_buf = raw if isinstance(raw, bytearray) else bytearray(memoryview(raw))
                if len(backing_buf) != block.nbytes:
                    raise StorageError(f"Short read for {name}: expected {block.nbytes} bytes, read {len(backing_buf)}")
                tensor = torch.frombuffer(backing_buf, dtype=dtype).reshape(block.shape)
            if block.compression == CompressionKind.INT8_AFFINE:
                if block.scale is None:
                    raise StorageError(f"int8_affine block {name} missing scale")
                logical_dtype_name = block.logical_dtype or "float32"
                logical_dtype = getattr(torch, logical_dtype_name, None)
                if logical_dtype is None:
                    raise StorageError(f"Unsupported logical dtype {logical_dtype_name} for {name}")
                logical_shape = block.logical_shape or block.shape
                tensor = ((tensor.float() - float(block.zero_point)) * float(block.scale)).to(logical_dtype)
                tensor = tensor.reshape(logical_shape)
                backing_buf = None  # compressed path owns new storage
            if pin and not tensor.is_pinned():
                tensor = tensor.pin_memory()
                backing_buf = None
            with self._lock:
                if self._closed:
                    raise StorageError("Streaming store closed while loading a parameter")
                self._stats.reads += 1
                self._stats.bytes_read += block.nbytes
                self._stats.io_time_s += io_end - io_start
                self._io_intervals.append(IoInterval(name=name, start_s=io_start, end_s=io_end, nbytes=block.nbytes))
                self._cache[name] = tensor
                if backing_buf is None:
                    self._cache_bufs.pop(name, None)
                else:
                    self._cache_bufs[name] = backing_buf
                self._cache.move_to_end(name)
                self._staging.pop(name, None)
                self._stats.peak_resident_bytes = max(self._stats.peak_resident_bytes, self._resident_bytes())
                return tensor
        except Exception:
            with self._lock:
                self._staging.pop(name, None)
            raise
        finally:
            if native_acquired and native_store is not None:
                with contextlib.suppress(Exception):
                    native_store.release(name)
            if owns_load:
                with self._lock:
                    event = self._inflight.pop(name, None)
                if event is not None:
                    event.set()

    def _resident_bytes(self) -> int:
        cached = sum(self._blocks[n].nbytes for n in self._cache)
        staging = sum(self._staging.values())
        return cached + staging

    def _evict_if_needed(self, incoming: int) -> None:
        resident = self._resident_bytes()
        if resident + incoming <= self._budget:
            return
        for name in list(self._cache.keys()):
            if resident + incoming <= self._budget:
                break
            if self._pinned.get(name):
                continue
            self._cache.pop(name, None)
            self._cache_bufs.pop(name, None)
            resident -= self._blocks[name].nbytes
            self._stats.evictions += 1
        if resident + incoming > self._budget:
            pinned = sum(self._blocks[n].nbytes for n in self._cache if self._pinned.get(n))
            staging = sum(self._staging.values())
            raise MemoryCapacityError(
                f"Cannot stage {incoming} bytes within a {self._budget} byte budget; "
                f"{pinned} bytes are pinned by in-flight regions"
                + (f" and {staging} bytes are staging" if staging else "")
                + ". Increase ram_budget_bytes or reduce max_region_nodes."
            )
