"""NativeStreamingStore owns pack bytes + prefetch; Python tensorizes."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tensortorrent.errors import StorageError
from tensortorrent.runtime.tensor_store import StreamingParameterStore
from tensortorrent.storage.pack import pack_state_dict


def test_native_streaming_store_used_for_pack_io(tmp_path: Path) -> None:
    tensors = {"w": torch.randn(64, 64)}
    pack = pack_state_dict(tensors, tmp_path / "m.pack")
    store = StreamingParameterStore(pack.path, {"env_w": "w"}, budget_bytes=1 << 20)
    try:
        stats = store.stats()
        assert stats["native_streaming"] is True
        assert store._native_store is not None
        store.prefetch(("env_w",))
        got = store.acquire("env_w")
        torch.testing.assert_close(got, tensors["w"])
        store.release(("env_w",))
        native = store.stats()["native_store"]
        assert int(native["bytes_read"]) >= tensors["w"].nbytes
        assert native["prefetch_dropped"] == 0
        assert native["native_streaming"] is True
    finally:
        store.close()


def test_failed_decode_releases_native_lease(tmp_path: Path) -> None:
    pack = pack_state_dict({"w": torch.ones(1)}, tmp_path / "m.pack")
    store = StreamingParameterStore(pack.path, {"env_w": "w"}, budget_bytes=1 << 20)

    class BrokenDtypeStore:
        releases = 0

        def stats(self) -> dict[str, int]:
            return {}

        def acquire_bytes(self, name: str) -> bytearray:
            return bytearray(4)

        def release(self, name: str) -> None:
            self.releases += 1

        def close(self) -> None:
            return None

    original = store._native_store
    assert original is not None
    original.close()
    broken = BrokenDtypeStore()
    store._native_store = broken
    store._blocks["w"].dtype = "not_a_torch_dtype"
    try:
        with pytest.raises(StorageError, match="Unsupported stored dtype"):
            store.acquire("env_w")
        assert broken.releases == 1
        assert store._staging == {}
    finally:
        store.close()


def test_native_read_into_checks_size_and_preserves_bytes(tmp_path: Path) -> None:
    tensor = torch.arange(64, dtype=torch.float32)
    pack = pack_state_dict({"w": tensor}, tmp_path / "m.pack")
    store = StreamingParameterStore(pack.path, {"env_w": "w"}, budget_bytes=tensor.nbytes)
    try:
        native = store._native_store
        assert native is not None
        with pytest.raises(BufferError):
            native.read_into("w", bytearray(1))
        output = torch.empty_like(tensor)
        native.read_into("w", output.view(torch.uint8).numpy())
        torch.testing.assert_close(output, tensor)
    finally:
        store.close()
