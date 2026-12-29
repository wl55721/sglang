import os
import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import MINIMAX_M2_WEIGHTS_PATH
from sglang.test.ascend.test_mmlu import TestMMLU
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=300, suite="full-test-8-npu-a3", nightly=True)


class TestFuseEPMinimaxM2Bf16(GSM8KAscendMixin, TestMMLU, CustomTestCase):
    """Testcase: Verify that the MiniMax-M2 BF16 model on 8 NPU cards achieves the preset
    accuracy on the MMLU and GSM8K datasets when the Ascend FuseEP MoE A2A backend is enabled
    with fuseep mode 2 (dispatch_ffn_combine). FuseEP only supports bfloat16 weights because
    Ascend's Dispatch & Combine kernels do not support fp16.

    [Test Category] Expert Parallelism
    [Test Target] --moe-a2a-backend ascend_fuseep;--fuseep-mode;--dtype bfloat16
    """

    model = MINIMAX_M2_WEIGHTS_PATH
    timeout_for_server_launch = 6000
    other_args = [
        "--trust-remote-code",
        "--device",
        "npu",
        "--tp-size",
        "8",
        "--dtype",
        "bfloat16",
        "--moe-a2a-backend",
        "ascend_fuseep",
        "--fuseep-mode",
        "2",
        "--mem-fraction-static",
        0.7,
        "--max-running-requests",
        64,
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--disable-radix-cache",
        "--watchdog-timeout",
        9000,
    ]
    env = {
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "STREAMS_PER_DEVICE": "32",
        "DEEPEP_HCCL_BUFFSIZE": "1024",
        "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "4096",
        "TASK_QUEUE_ENABLE": "1",
        "TRANSFORMERS_VERBOSITY": "error",
        **os.environ,
    }

    # MMLU Configs
    mmlu_num_examples = 128
    accuracy_mmlu_threshold = 0.7  # MMLU accuracy ≥0.7

    # GSM8K Configs
    accuracy = 0.9  # GSM8K accuracy ≥0.9
    num_questions = 200
    gsm8k_num_shots = 5


if __name__ == "__main__":
    unittest.main()
