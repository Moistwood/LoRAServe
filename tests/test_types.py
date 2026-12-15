import unittest

from engine.config import EngineConfig
from engine.types import Request, SamplingParams, Sequence, SequenceStatus


class TestTypes(unittest.TestCase):
    def test_sequence_from_request_copies_prompt(self) -> None:
        prompt = [1, 2, 3]
        request = Request(prompt_ids=prompt, tenant_id="t1", adapter_id="support")
        seq = Sequence.from_request(request)
        self.assertEqual(seq.token_ids, [1, 2, 3])
        self.assertEqual(seq.num_prompt_tokens, 3)
        self.assertEqual(seq.num_generated_tokens, 0)
        self.assertEqual(seq.status, SequenceStatus.WAITING)
        seq.token_ids.append(4)
        self.assertEqual(prompt, [1, 2, 3])

    def test_sampling_params_validation(self) -> None:
        with self.assertRaises(ValueError):
            SamplingParams(max_tokens=-1)
        with self.assertRaises(ValueError):
            SamplingParams(temperature=-0.1)
        with self.assertRaises(ValueError):
            SamplingParams(top_p=0.0)

    def test_engine_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            EngineConfig(block_size=0)
        with self.assertRaises(ValueError):
            EngineConfig(gpu_memory_utilization=1.5)
        cfg = EngineConfig()
        self.assertEqual(cfg.model_name, "Qwen/Qwen2.5-0.5B-Instruct")


if __name__ == "__main__":
    unittest.main()
