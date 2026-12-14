"""Disk streaming under a RAM budget, with real reads and double buffering."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

import tensortorrent as tt
from tensortorrent.errors import MemoryCapacityError
from tensortorrent.runtime.tensor_store import (
    ResidentParameterStore,
    StreamingParameterStore,
)
from tensortorrent.storage.pack import pack_state_dict


class Deep(nn.Module):
    """Enough distinct weights that a small budget forces eviction and re-reads."""

    def __init__(self, width: int = 64, layers: int = 6) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(width, width) for _ in range(layers))
        self.head = nn.Linear(width, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = torch.relu(layer(x))
        return self.head(x)


def _streaming_config(budget: int, prefetch: int = 1) -> tt.CompileConfig:
    return tt.CompileConfig(ram_budget_bytes=budget, prefetch_distance=prefetch, allow_gpu=False)


def test_resident_store_is_used_when_weights_fit() -> None:
    compiled = tt.compile(Deep().eval(), (torch.randn(2, 64),))
    stats = compiled._executor.parameter_store.stats()
    assert stats["kind"] in {"resident", "eager_fused"}
    assert stats["resident_bytes"] > 0


def test_ram_budget_triggers_disk_streaming_and_matches_eager() -> None:
    model = Deep().eval()
    x = torch.randn(3, 64)
    with torch.no_grad():
        expected = model(x)
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    compiled = tt.compile(model, (x,), config=_streaming_config(total // 4))
    stats = compiled._executor.parameter_store.stats()
    assert stats["kind"] == "streaming"
    assert stats["budget_bytes"] < total

    torch.testing.assert_close(compiled(x), expected)
    stats = compiled._executor.parameter_store.stats()
    assert stats["reads"] > 0, "streaming store performed no reads"
    assert stats["bytes_read"] > 0
    assert stats["peak_resident_bytes"] <= stats["budget_bytes"]


def test_streaming_store_reads_real_bytes_from_the_pack(tmp_path: Path) -> None:
    tensors = {"a.weight": torch.randn(16, 16), "b.weight": torch.randn(8, 8)}
    pack = pack_state_dict(tensors, tmp_path / "m.pack")
    bindings = {"env_a": "a.weight", "env_b": "b.weight"}
    store = StreamingParameterStore(pack.path, bindings, budget_bytes=1 << 20)
    try:
        torch.testing.assert_close(store.acquire("env_a"), tensors["a.weight"])
        torch.testing.assert_close(store.acquire("env_b"), tensors["b.weight"])
        stats = store.stats()
        assert stats["reads"] == 2
        assert stats["bytes_read"] == sum(t.numel() * t.element_size() for t in tensors.values())
    finally:
        store.close()


def test_streaming_store_evicts_under_budget(tmp_path: Path) -> None:
    tensors = {f"w{i}": torch.randn(32, 32) for i in range(4)}
    block = 32 * 32 * 4
    pack = pack_state_dict(tensors, tmp_path / "m.pack")
    bindings = {f"env{i}": f"w{i}" for i in range(4)}
    store = StreamingParameterStore(pack.path, bindings, budget_bytes=block * 2)
    try:
        for i in range(4):
            name = f"env{i}"
            torch.testing.assert_close(store.acquire(name), tensors[f"w{i}"])
            store.release((name,))
        stats = store.stats()
        assert stats["evictions"] > 0
        assert stats["peak_resident_bytes"] <= block * 2
    finally:
        store.close()


def test_streaming_store_rejects_budget_smaller_than_one_block(tmp_path: Path) -> None:
    pack = pack_state_dict({"w": torch.randn(64, 64)}, tmp_path / "m.pack")
    with pytest.raises(MemoryCapacityError, match="cannot hold the largest"):
        StreamingParameterStore(pack.path, {"env": "w"}, budget_bytes=16)


def test_prefetch_performs_real_io_ahead_of_use(tmp_path: Path) -> None:
    tensors = {f"w{i}": torch.randn(64, 64) for i in range(4)}
    pack = pack_state_dict(tensors, tmp_path / "m.pack")
    bindings = {f"env{i}": f"w{i}" for i in range(4)}
    store = StreamingParameterStore(pack.path, bindings, budget_bytes=1 << 20)
    try:
        store.prefetch(tuple(bindings))
        for i in range(4):
            torch.testing.assert_close(store.acquire(f"env{i}"), tensors[f"w{i}"])
        stats = store.stats()
        assert stats["prefetch_submitted"] == 4
        assert stats["reads"] == 4
        assert stats["bytes_read"] == sum(t.numel() * t.element_size() for t in tensors.values())
        # Every acquire was satisfied by cache or by a prefetch already in flight.
        assert stats["cache_misses"] == 0
    finally:
        store.close()


def test_double_buffering_overlaps_the_next_region_load() -> None:
    """While a region computes, the next region's weights are already being read."""
    model = Deep(width=128, layers=6).eval()
    x = torch.randn(8, 128)
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    compiled = tt.compile(model, (x,), config=_streaming_config(total // 3, prefetch=1))
    with torch.no_grad():
        expected = model(x)
    torch.testing.assert_close(compiled(x), expected)
    stats = compiled._executor.parameter_store.stats()
    assert stats["kind"] == "streaming"
    assert stats["prefetch_submitted"] > 0, "no prefetch was issued"
    overlapped = stats["prefetch_hits"] + stats["cache_hits"] + stats["waits_for_prefetch"]
    assert overlapped > 0, "prefetched blocks were never consumed"
    assert stats["io_time_s"] > 0
    assert stats["io_interval_count"] > 0
    # Overlap seconds are derived from timed pread ∩ region compute windows.
    assert stats["io_overlapped_with_compute_s"] >= 0.0
    assert stats["exposed_io_s"] >= 0.0
    assert stats["duplicate_reads_avoided"] >= 0


def test_prefetch_before_compute_can_overlap_slow_regions() -> None:
    """Next-region native pread overlaps current compute when the budget holds both."""
    import time

    # Wider layers → measurable pack I/O; native store owns pread (no Python os.pread).
    model = Deep(width=256, layers=6).eval()
    x = torch.randn(4, 256)
    layer_bytes = model.layers[0].weight.nbytes + model.layers[0].bias.nbytes
    # Room for the live region plus one prefetched successor, but not the whole model.
    budget = layer_bytes * 3
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    assert budget < total
    compiled = tt.compile(
        model,
        (x,),
        config=tt.CompileConfig(ram_budget_bytes=budget, prefetch_distance=1, max_region_nodes=2, allow_gpu=False),
    )
    assert compiled.executor.parameter_store.stats()["kind"] == "streaming"
    assert len(compiled.regions) >= 3

    se = compiled.executor._schedule_executor
    assert se is not None
    original = dict(se._callables)

    def slow_wrap(call):  # type: ignore[no-untyped-def]
        def wrapped(*args, **kwargs):  # type: ignore[no-untyped-def]
            time.sleep(0.03)
            return call(*args, **kwargs)

        return wrapped

    se._callables.clear()
    se._callables.update({rid: slow_wrap(call) for rid, call in original.items()})
    with torch.no_grad():
        expected = model(x)
    torch.testing.assert_close(compiled(x), expected)
    stats = compiled.executor.parameter_store.stats()
    assert stats["prefetch_submitted"] > 0
    assert stats["io_overlapped_with_compute_s"] > 0.0, stats
    compiled.close()


def test_prefetch_io_intervals_overlap_compute_windows(tmp_path: Path) -> None:
    """Overlap is proven from timed native pread windows, not merely submitting futures."""
    import time

    tensors = {f"w{i}": torch.randn(512, 512) for i in range(4)}
    pack = pack_state_dict(tensors, tmp_path / "m.pack")
    bindings = {f"env{i}": f"w{i}" for i in range(4)}
    store = StreamingParameterStore(pack.path, bindings, budget_bytes=1 << 23)
    try:
        store.begin_execution()
        compute_start = time.perf_counter()
        store.prefetch(tuple(bindings))
        # Hold a compute window open while the native store performs real reads.
        time.sleep(0.05)
        for i in range(4):
            torch.testing.assert_close(store.acquire(f"env{i}"), tensors[f"w{i}"])
        compute_end = time.perf_counter()
        store.record_compute_intervals([(compute_start, compute_end)])
        stats = store.stats()
        assert stats["reads"] == 4
        assert stats["io_time_s"] > 0
        assert stats["io_overlapped_with_compute_s"] > 0, (
            f"no timed I/O∩compute overlap; io={stats['io_time_s']}, "
            f"exposed={stats['exposed_io_s']}, intervals={stats.get('io_interval_count')}"
        )
        assert stats["exposed_io_s"] >= 0
        assert stats["io_overlapped_with_compute_s"] <= stats["io_time_s"] + 1e-6
    finally:
        store.close()


def test_interval_helpers_merge_and_intersect() -> None:
    from tensortorrent.runtime.tensor_store import intersect_interval_length, merge_intervals

    assert merge_intervals([(0.0, 1.0), (0.5, 1.5), (2.0, 2.5)]) == [(0.0, 1.5), (2.0, 2.5)]
    assert intersect_interval_length([(0.0, 1.0), (2.0, 3.0)], [(0.5, 2.5)]) == pytest.approx(1.0)


def test_prefetch_can_be_disabled() -> None:
    model = Deep().eval()
    x = torch.randn(2, 64)
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    compiled = tt.compile(model, (x,), config=_streaming_config(total // 2, prefetch=0))
    with torch.no_grad():
        expected = model(x)
    torch.testing.assert_close(compiled(x), expected)
    stats = compiled._executor.parameter_store.stats()
    assert stats["prefetch_submitted"] == 0
    assert stats["reads"] > 0


def test_streaming_survives_repeated_calls() -> None:
    model = Deep().eval()
    x = torch.randn(2, 64)
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    compiled = tt.compile(model, (x,), config=_streaming_config(total // 4))
    with torch.no_grad():
        expected = model(x)
    for _ in range(3):
        torch.testing.assert_close(compiled(x), expected)
    stats = compiled._executor.parameter_store.stats()
    assert stats["peak_resident_bytes"] <= stats["budget_bytes"]


def test_streaming_records_measured_pack_pread_bandwidth() -> None:
    model = Deep().eval()
    x = torch.randn(2, 64)
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    compiled = tt.compile(model, (x,), config=_streaming_config(total // 4))
    storage = compiled.specialized.profile.get("storage")
    assert storage is not None
    assert storage["measured"] is True
    assert storage["bytes_per_s"] > 0
    assert any("storage_pread_measured=" in note for note in compiled.specialized.plan.notes)

    from tensortorrent.runtime.simulator.discrete_event import simulate_schedule

    sim = simulate_schedule(compiled.specialized.schedule, compiled._machine)
    reads = [e for e in sim.timeline if e["opcode"] in ("Prefetch", "Load") and e["nbytes"]]
    assert reads
    for event in reads:
        assert event["end_s"] - event["start_s"] == pytest.approx(event["nbytes"] / storage["bytes_per_s"])
    assert compiled.specialized.validation["simulated_makespan_s"] == pytest.approx(sim.makespan_s)


def test_allow_nvme_streaming_false_rejects_overbudget_compile() -> None:
    model = Deep().eval()
    x = torch.randn(2, 64)
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    with pytest.raises(MemoryCapacityError, match="allow_nvme_streaming=False"):
        tt.compile(
            model,
            (x,),
            config=tt.CompileConfig(ram_budget_bytes=total // 4, allow_nvme_streaming=False, allow_gpu=False),
        )


def test_streaming_state_dict_returns_real_weights() -> None:
    """Placeholders enforce the RAM budget; state_dict must still expose real tensors."""
    model = Deep(width=64, layers=4).eval()
    x = torch.randn(2, 64)
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    compiled = tt.compile(model, (x,), config=_streaming_config(total // 3))
    assert compiled.executor.parameter_store.stats()["kind"] == "streaming"
    # Module attributes stay empty so the budget is not silently defeated.
    for _, tensor in compiled.graph_module.state_dict().items():
        assert tensor.numel() == 0
    sd = compiled.state_dict()
    eager = model.state_dict()
    for name, expected in eager.items():
        key = f"graph_module.{name}"
        assert key in sd, key
        torch.testing.assert_close(sd[key], expected)
    # Rematerializing for state_dict must not leave the budget permanently raised.
    stats = compiled.executor.parameter_store.stats()
    assert stats["peak_resident_bytes"] <= stats["budget_bytes"]
    compiled.close()


def test_streaming_save_and_reload_keeps_numerics(tmp_path: Path) -> None:
    model = Deep(width=64, layers=4).eval()
    x = torch.randn(2, 64)
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    # Save/reload recompiles once more. Region measurement and torch.compile are
    # not under test here; leaving them on makes this ~2× measured compile and
    # trips the global 120s pytest timeout on slower CI (Py3.10 CPU runners).
    config = tt.CompileConfig(
        ram_budget_bytes=total // 3,
        prefetch_distance=1,
        allow_gpu=False,
        use_torch_compile=False,
        measure_regions=False,
    )
    compiled = tt.compile(model, (x,), config=config)
    with torch.no_grad():
        expected = model(x)
    compiled.save(tmp_path / "saved")
    assert (tmp_path / "saved" / "model.pack").exists()
    reloaded = tt.load_compiled(
        tmp_path / "saved",
        config=config,
    )
    torch.testing.assert_close(reloaded(x), expected)
    assert reloaded.executor.parameter_store.stats()["kind"] == "streaming"
    assert (
        Path(reloaded.executor.parameter_store.stats()["pack_path"]).resolve()
        == (tmp_path / "saved" / "model.pack").resolve()
    )
    compiled.close()
    reloaded.close()


def test_resident_store_reports_unknown_parameters() -> None:
    from tensortorrent.errors import StorageError

    store = ResidentParameterStore({"a": torch.zeros(2)})
    with pytest.raises(StorageError, match="Unknown parameter"):
        store.acquire("missing")


def test_prefetch_distance_two_stays_under_budget() -> None:
    model = Deep(width=64, layers=8).eval()
    x = torch.randn(2, 64)
    layer = model.layers[0].weight.nbytes + model.layers[0].bias.nbytes
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    budget = layer * 4
    assert budget < total
    compiled = tt.compile(
        model,
        (x,),
        config=tt.CompileConfig(ram_budget_bytes=budget, prefetch_distance=2, max_region_nodes=2, allow_gpu=False),
    )
    assert compiled.executor.parameter_store.stats()["kind"] == "streaming"
    with torch.no_grad():
        expected = model(x)
    torch.testing.assert_close(compiled(x), expected)
    stats = compiled.executor.parameter_store.stats()
    assert stats["prefetch_submitted"] > 0
    assert stats["peak_resident_bytes"] <= stats["budget_bytes"]
    compiled.close()


def test_streaming_overlap_stats_are_per_call_not_cumulative() -> None:
    model = Deep(width=64, layers=4).eval()
    x = torch.randn(2, 64)
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    compiled = tt.compile(model, (x,), config=_streaming_config(total // 3))
    store = compiled.executor.parameter_store
    compiled(x)
    first_intervals = len(store.io_intervals())
    first_reads = store.stats()["reads"]
    compiled(x)
    second_intervals = len(store.io_intervals())
    second_reads = store.stats()["reads"]
    # Lifetime read counters grow, but I/O windows are scoped to the latest run.
    assert second_reads >= first_reads
    assert second_intervals <= first_intervals + 2
    compiled.close()


def test_streaming_with_forced_concurrency_stays_under_budget() -> None:
    class Branch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Linear(64, 64)
            self.left = nn.Linear(64, 64)
            self.right = nn.Linear(64, 64)
            self.head = nn.Linear(64, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.relu(self.stem(x))
            return self.head(torch.relu(self.left(h)) + torch.tanh(self.right(h)))

    model = Branch().eval()
    x = torch.randn(4, 64)
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    largest = max(p.numel() * p.element_size() for p in model.parameters())
    # Stream the model, but keep enough headroom for two concurrent linears + prefetch.
    budget = min(total - 1, largest * 4)
    assert budget > largest * 2
    compiled = tt.compile(
        model,
        (x,),
        config=tt.CompileConfig(
            ram_budget_bytes=budget, max_concurrent_regions=2, prefetch_distance=1, max_region_nodes=1, allow_gpu=False
        ),
    )
    assert compiled.executor.parameter_store.stats()["kind"] == "streaming"
    assert compiled.executor.max_workers >= 2
    with torch.no_grad():
        expected = model(x)
    for _ in range(3):
        torch.testing.assert_close(compiled(x), expected)
        stats = compiled.executor.parameter_store.stats()
        assert stats["peak_resident_bytes"] <= stats["budget_bytes"]
    compiled.close()


def test_shared_weights_and_buffers_stream_correctly() -> None:
    class Shared(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shared = nn.Linear(64, 64)
            self.head = nn.Linear(64, 8)
            self.register_buffer("scale", torch.ones(64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(torch.relu(self.shared(torch.relu(self.shared(x)))) * self.scale)

    model = Shared().eval()
    x = torch.randn(2, 64)
    largest = max(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()))
    compiled = tt.compile(
        model,
        (x,),
        config=tt.CompileConfig(
            ram_budget_bytes=largest + 1024,
            max_region_nodes=1,
            prefetch_distance=1,
            allow_gpu=False,
        ),
    )
    assert compiled.executor.parameter_store.stats()["kind"] == "streaming"
    assert len(set(compiled.program.state_bindings.values())) == len(compiled.program.state_bindings)
    with torch.no_grad():
        expected = model(x)
    torch.testing.assert_close(compiled(x), expected)
    stats = compiled.executor.parameter_store.stats()
    assert stats["duplicate_reads_avoided"] > 0
    assert stats["peak_resident_bytes"] <= stats["budget_bytes"]
    sd = compiled.state_dict()
    torch.testing.assert_close(sd["graph_module.shared.weight"], model.shared.weight)
    torch.testing.assert_close(sd["graph_module.scale"], model.scale)
    compiled.close()


def test_compile_trace_respects_streaming_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from tensortorrent.compile import eager_cpu

    def unexpected(*args, **kwargs):
        pytest.fail("export-free path bypassed the streaming budget")

    monkeypatch.setattr(eager_cpu, "should_prefer_eager_cpu_without_export", unexpected)
    monkeypatch.setattr(eager_cpu, "should_prefer_eager_gpu_without_export", unexpected)
    model = Deep().eval()
    x = torch.randn(2, 64)
    expected = model(x).detach()
    trace = tmp_path / "trace.json"
    cfg = tt.CompileConfig(ram_budget_bytes=40000, use_torch_compile=False)
    with tt.compile(model, ((x,), {}), cfg, devices="cpu", trace_path=trace) as compiled:
        assert compiled.executor.parameter_store.stats()["bytes_read"] > 0
        torch.testing.assert_close(compiled(x), expected)
    events = json.loads(trace.read_text())["traceEvents"]
    assert any(event.get("ph") == "X" and "dur" in event for event in events)
