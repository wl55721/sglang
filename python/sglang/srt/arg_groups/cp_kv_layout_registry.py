# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Zero-dependency registry for platform-contributed CP KV layouts.

This lives under ``arg_groups`` — not ``platforms`` — on purpose. Importing
anything from the ``platforms`` package executes its package init, which
eagerly imports every platform class (cuda, mlu, npu, ...), and some of those
(e.g. ``mlu.py``) import ``sglang.srt.runtime_context``. ``arg_groups.choices``
is imported extremely early — ``runtime_context`` installs parallel properties
at module scope — so if this registry lived under ``platforms``, that early
import would cycle back into the half-initialized ``runtime_context``. Keep
this file import-free; registered factories import their heavy strategy
classes lazily, at first use.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any, Callable


class ContextParallelStrategyKind(IntEnum):
    """Context parallel strategy identifiers."""

    NONE = 0
    ZIGZAG = 1
    INTERLEAVE = 2

    @classmethod
    def from_string(cls, value: str) -> ContextParallelStrategyKind:
        if value == "zigzag":
            return cls.ZIGZAG
        if value == "interleave":
            return cls.INTERLEAVE
        raise ValueError(
            f"Unknown cp_strategy={value!r}; expected one of {{'zigzag', 'interleave'}}"
        )

    @property
    def cli_value(self) -> str:
        return {
            ContextParallelStrategyKind.NONE: "none",
            ContextParallelStrategyKind.ZIGZAG: "zigzag",
            ContextParallelStrategyKind.INTERLEAVE: "interleave",
        }[self]


# Names surfaced as --cp-kv-layout argparse choices. ``register_cp_kv_layout``
# mutates this list in place, so a reference captured before registration
# (argparse ``choices=``) observes later registrations.
CP_KV_LAYOUT_CHOICES: list[str] = []

_REGISTERED_CP_KV_LAYOUTS: dict[
    str, tuple[Callable[..., Any], ContextParallelStrategyKind]
] = {}


def register_cp_kv_layout(
    name: str,
    factory: Callable[..., Any],
    *,
    kind: ContextParallelStrategyKind,
) -> None:
    """Register a KV layout factory for its compatible compute kind."""
    if name in _REGISTERED_CP_KV_LAYOUTS:
        # Platform modules import once per process, but a defensive no-op
        # keeps a double registration from extending the CLI choices twice.
        return
    _REGISTERED_CP_KV_LAYOUTS[name] = (factory, kind)
    CP_KV_LAYOUT_CHOICES.append(name)
