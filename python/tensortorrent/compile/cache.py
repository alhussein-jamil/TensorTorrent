"""Artifact cache and fingerprint helpers."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from tensortorrent.compile.artifacts import SpecializedArtifact
from tensortorrent.hardware.fingerprint import machine_fingerprint
from tensortorrent.hardware.storage_bench import StorageBenchResult, benchmark_pack_payload
from tensortorrent.ir.resource_graph import (
    ComputeClass,
    LinkClass,
    MemoryClass,
    ResourceGraph,
    ResourceId,
    ResourceKind,
    TransferLink,
)


def measure_pack(machine: ResourceGraph, pack_path: Path) -> tuple[ResourceGraph, StorageBenchResult | None]:
    """Calibrate the logical disk endpoint used by Rust Load and Prefetch."""
    from tensortorrent.storage.pack import load_pack_manifest

    manifest = load_pack_manifest(pack_path)
    tensors = manifest.get("tensors") or []
    if not tensors:
        return machine, None
    largest = max(tensors, key=lambda entry: int(entry.get("nbytes", 0)))
    result = benchmark_pack_payload(
        pack_path,
        offset=int(largest["offset"]),
        nbytes=int(largest["nbytes"]),
    )
    if not result.measured or result.bytes_per_s <= 0:
        return machine, result

    hosts = {"cpu"}
    hosts.update(
        name
        for name, mem in machine.memory.items()
        if mem.memory_class in (MemoryClass.NUMA_RAM, MemoryClass.PINNED_HOST)
    )
    hosts.update(
        name
        for name, dev in machine.compute.items()
        if dev.compute_class in (ComputeClass.CPU_SOCKET, ComputeClass.CPU_NUMA_POOL)
    )
    # Keep the caller's topology intact. Pack links take precedence over generic disk priors.
    calibrated = replace(machine, links={})
    for host in sorted(hosts):
        calibrated.add_link(
            TransferLink(
                id=ResourceId(ResourceKind.LINK, f"pack_read::{host}"),
                link_class=LinkClass.STORAGE,
                source="disk",
                destination=host,
                measured=True,
                latency_s=0.0,
                bytes_per_s=result.bytes_per_s,
            )
        )
    for name, link in machine.links.items():
        calibrated.links.setdefault(name, link)
    return calibrated, result


def _attach_storage_measurement(result: StorageBenchResult, specialized: SpecializedArtifact) -> None:
    specialized.profile["storage"] = result.as_dict()
    specialized.validation["storage"] = result.as_dict()
    if result.measured:
        mbps = result.bytes_per_s / (1 << 20)
        specialized.plan.notes.append(
            f"storage_pread_measured={mbps:.1f} MiB/s "
            f"({result.nbytes} bytes in {result.latency_s * 1e3:.3f} ms; {result.notes})"
        )
    else:
        specialized.plan.notes.append(f"storage_pread_unmeasured: {result.notes}")


def needs_respecialization(artifact_dir: Path, current_fingerprint: str | None = None) -> bool:
    """True when no matching fingerprint exists for this machine.

    Looks at both the artifact root and ``specialized/fingerprint`` because
    ``SpecializedArtifact.save`` writes under ``specialized/`` while
    ``CompiledModule.save`` also mirrors the fingerprint at the root.
    """
    current = current_fingerprint or machine_fingerprint()
    for relative in ("fingerprint", "specialized/fingerprint"):
        fp_path = artifact_dir / relative
        if not fp_path.exists():
            continue
        stored = fp_path.read_text(encoding="utf-8").strip()
        return stored != current
    return True
