"""Compare serialized and planner-selected weight transfers on one CUDA GPU."""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from pathlib import Path

import torch
from torch import nn

import tensortorrent as tt
from tensortorrent.runtime.tensor_store import intersect_interval_length, merge_intervals


def measure(*, disk: bool, distance: int) -> None:
    torch.manual_seed(567)
    model = nn.Sequential(*(nn.Linear(2048, 2048, bias=False) for _ in range(10))).eval()
    x = torch.randn(1024, 2048)
    with torch.no_grad():
        expected = model(x)

    with tempfile.TemporaryDirectory(dir=".") as directory:
        root = Path(directory).resolve()
        config = tt.CompileConfig(
            cache_dir=str(root),
            ram_budget_bytes=56 << 20 if disk else None,
            vram_budget_bytes=128 << 20,
            max_region_nodes=1,
            prefetch_distance=distance,
            adaptive_prefetch=False,
            use_torch_compile=False,
            online_profile_feedback=False,
        )
        with tt.compile(model, (x,), config=config, devices="cuda") as compiled:

            def run() -> float:
                torch.cuda.synchronize()
                start = time.perf_counter()
                output = compiled(x)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                torch.testing.assert_close(output.cpu(), expected, rtol=1e-4, atol=1e-5)
                return elapsed * 1e3

            run()
            torch.cuda.reset_peak_memory_stats()
            median = statistics.median(run() for _ in range(7))
            peak = torch.cuda.max_memory_allocated() / (1 << 20)
            with torch.profiler.profile() as profiler:
                compiled(x)
                torch.cuda.synchronize()
            trace = root / "trace.json"
            profiler.export_chrome_trace(str(trace))
            events = json.loads(trace.read_text())["traceEvents"]
            copies, kernels = [], []
            for event in events:
                if event.get("cat") == "kernel":
                    kernels.append((event["ts"], event["ts"] + event["dur"]))
                elif event.get("cat") == "gpu_memcpy" and "HtoD" in event["name"]:
                    copies.append((event["ts"], event["ts"] + event["dur"]))
            if not kernels or not copies:
                raise RuntimeError("CUDA trace lacks kernel or H2D events. Check CUPTI support.")
            copy_us = sum(end - start for start, end in merge_intervals(copies))
            overlap_us = intersect_interval_length(copies, kernels)
            assert 0 <= overlap_us <= copy_us
            print(
                f"source={'pack' if disk else 'ram'} requested={distance} "
                f"selected={compiled.specialized.plan.prefetch_distance} median_ms={median:.2f} "
                f"peak_mib={peak:.2f} h2d_ms={copy_us / 1000:.2f} overlap_ms={overlap_us / 1000:.2f} "
                f"hidden={overlap_us / copy_us:.1%}",
                flush=True,
            )


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for transfer profiling.")
    for stream in (False, True):
        for depth in (0, 1):
            measure(disk=stream, distance=depth)
