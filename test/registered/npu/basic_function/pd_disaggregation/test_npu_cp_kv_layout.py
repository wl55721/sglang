"""E2E skeleton for the ``--cp-kv-layout zigzag-sharded-padded`` NPU layout.

Skeleton only: the manual verification target is a four-node Kimi-K3 PD
deployment on A3. Enable once that hardware window is available.

Manual launch (prefill side; decode side is a plain PD decode server without
the CP flags):

    python -m sglang.launch_server <K3_WEIGHTS> \
        --disaggregation-mode prefill \
        --disaggregation-transfer-backend mooncake \
        --disaggregation-bootstrap-port 8996 \
        --enable-prefill-cp \
        --cp-strategy zigzag \
        --cp-kv-layout zigzag-sharded-padded \
        --attn-cp-size N --tp-size N \
        --disable-prefill-cuda-graph \
        --disable-decode-cuda-graph \
        --disable-radix-cache \
        --attention-backend ascend

Checks to assert when enabled:

* accuracy (GPQA / long-context) within 1% of the layout-off baseline;
* ``server_info``'s max_total_num_tokens grows ~N x (page groups are 1/N);
* NPU HBM saved on the KV pool vs the layout-off baseline.
"""

import unittest

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(
    est_time=600,
    suite="nightly-test-4-npu-a3",
    nightly=True,
    disabled=(
        "Needs a four-node Kimi-K3 PD mooncake cluster; enable when the "
        "hardware window is reserved."
    ),
)


@unittest.skip("Awaiting the four-node Kimi-K3 PD hardware window.")
class TestNPUCpKvLayoutZigzagShardedPadded(CustomTestCase):
    """Accuracy + KV-pool capacity test for the sharded-padded CP layout."""

    def test_placeholder(self):
        """Filled in with the GPQA/long-context comparison once enabled."""


if __name__ == "__main__":
    unittest.main()
