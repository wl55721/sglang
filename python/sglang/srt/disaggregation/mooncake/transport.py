from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import msgspec
import numpy as np

from sglang.srt.disaggregation.transport.base import (
    BufferKey,
    Copy,
    Handle,
    RemoteBuffers,
    Result,
    Status,
    Transport,
)
from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    TransferIntent,
)
from sglang.srt.utils.device import is_npu

# Ascend MemFabric rejects device memory ranges that are not 2 MiB aligned
# (HcommMemReg fails with rtsIpcMemGetExportKey "driver error: internal
# error"), so engine runs are rounded to 2 MiB bounds on NPU. Writes address
# memory by absolute address, so a covering run is equivalent to the slices it
# spans.
_MEMFABRIC_ALIGN = 2 * 1024 * 1024


class Registration(msgspec.Struct, frozen=True):
    key: BufferKey
    ptr: int
    length: int
    # GPU index, or -1 for page-locked host memory.
    device: int


class MooncakeRemoteBuffers(RemoteBuffers):
    def __init__(self, session_id: str, bases: Dict[BufferKey, int]):
        self.session_id = session_id
        # Mooncake addresses a peer write by its absolute target address.
        self.bases = bases


class MooncakeHandle(Handle):
    def __init__(self, result: Result):
        self.result = result


class MooncakeTransport(Transport):
    """Transport over the process-wide Mooncake engine (or its Ascend subclass).

    write() and write_all() block until batch_transfer_sync returns, then report
    DONE or FAILED; the binding's async batch status call (v0.3.13.post1) also
    blocks. A timeout can leave transfers running after FAILED, for T_err of
    about 5 s (ADR #44186). The protocol's worker threads supply concurrency.
    """

    def __init__(self, *, engine):
        # Shared with HiCache, the encoder and elastic EP: close() never destroys it.
        self._engine = engine
        # (ptr, length) each key is registered with. Keys sharing a region share
        # one engine registration: double registration fails in the engine.
        self._registrations: Dict[BufferKey, Tuple[int, int]] = {}
        # Engine-level runs actually registered, recomputed from _registrations
        # on every register/deregister.
        self._runs: List[Tuple[int, int]] = []
        # MemFabric requires 2 MiB aligned runs; other engines take the exact
        # regions.
        self._align = _MEMFABRIC_ALIGN if is_npu() else 1

    @property
    def session_id(self) -> str:
        return self._engine.get_session_id()

    def register(self, key: BufferKey, ptr: int, length: int, device: int) -> None:
        self.register_all(
            [Registration(key=key, ptr=ptr, length=length, device=device)]
        )

    def register_all(self, registrations: Sequence[Registration]) -> None:
        """Record `registrations` and register the merged engine runs in one
        batch_register call.

        The KV pool is handed out as per-layer slices with arbitrary offsets,
        and Ascend's MemFabric rejects every unaligned slice at the driver
        while only merging overlapping 2 MiB aligned ranges within one batch.
        So the engine receives the touching regions merged into covering runs,
        rounded to 2 MiB bounds on NPU, while `_registrations` keeps each
        key's own region: write_all() builds addresses as
        `_registrations[src][0] + offset`, and peers advertise their raw
        per-key ptrs, both of which the runs cover.
        """
        for r in registrations:
            if r.length == 0:
                # Elided DSA index-K layers keep a 0-row buffer for alignment;
                # the engine rejects zero-length regions and nothing writes them.
                continue
            self._registrations[r.key] = (r.ptr, r.length)
        self._sync_engine_runs()

    def deregister(self, keys: Sequence[BufferKey]) -> None:
        """Unregister `keys`, freeing runs no other key references."""
        for key in keys:
            self._registrations.pop(key, None)
        self._sync_engine_runs()

    def _compute_runs(self) -> List[Tuple[int, int]]:
        """Merge touching regions into covering runs, aligned on NPU."""
        runs: List[List[int]] = []
        for ptr, length in sorted(set(self._registrations.values())):
            start = ptr // self._align * self._align
            end = -(-(ptr + length) // self._align) * self._align
            if runs and start <= runs[-1][1]:
                runs[-1][1] = max(runs[-1][1], end)
            else:
                runs.append([start, end])
        return [(start, end - start) for start, end in runs]

    def _sync_engine_runs(self) -> None:
        runs = self._compute_runs()
        old, new = set(self._runs), set(runs)
        self._runs = runs
        # Free before adding: a grown run overlaps the run it replaces, and
        # re-registering over a live region fails in the engine.
        freed, added = old - new, new - old
        if freed:
            self._engine.batch_deregister([ptr for ptr, _ in sorted(freed)])
        if added:
            ptrs, lens = zip(*sorted(added))
            self._engine.batch_register(list(ptrs), list(lens))

    def import_registration(
        self, *, session_id: str, bases: Dict[BufferKey, int]
    ) -> MooncakeRemoteBuffers:
        """Import the current registration fields; the first write triggers
        the engine handshake with this session."""
        return MooncakeRemoteBuffers(session_id=session_id, bases=bases)

    def write(
        self,
        remote: MooncakeRemoteBuffers,
        src: BufferKey,
        dst: BufferKey,
        ranges: np.ndarray,
    ) -> MooncakeHandle:
        return self.write_all(remote, [Copy(src=src, dst=dst, ranges=ranges)])[0]

    def write_all(
        self, remote: MooncakeRemoteBuffers, copies: Sequence[Copy]
    ) -> List[MooncakeHandle]:
        """Copy all ranges in one blocking batch and return its result handle.
        An empty copy list returns no handles."""
        if not copies:
            return []
        # uint64: XPU pointers can set bit 63.
        src_addrs = [
            np.uint64(self._registrations[c.src][0]) + c.ranges[:, 0] for c in copies
        ]
        dst_addrs = [np.uint64(remote.bases[c.dst]) + c.ranges[:, 1] for c in copies]
        lengths = [c.ranges[:, 2] for c in copies]
        ret = self._engine.batch_transfer_sync(
            remote.session_id,
            np.concatenate(src_addrs).tolist(),
            np.concatenate(dst_addrs).tolist(),
            np.concatenate(lengths).tolist(),
            # Decode waits on every PD write, so all of them ride the foreground lane.
            TransferIntent.FOREGROUND,
        )
        if ret == 0:
            return [MooncakeHandle(Result(Status.DONE))]
        # A timeout can return -1 while the batch still accesses memory.
        return [
            MooncakeHandle(
                Result(Status.FAILED, reason=f"batch_transfer_sync returned {ret}")
            )
        ]

    def status(self, handle: MooncakeHandle) -> Result:
        return handle.result

    def send_probe(self, session_id: str) -> int:
        """Lifts the engine's blacklist of a failed session when it answers."""
        return self._engine.send_probe(session_id)

    def close(self) -> None:
        self.deregister(list(self._registrations))
