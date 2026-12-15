"""Tests for the M3 multi-LoRA benchmark workload helpers and serial baseline."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def _load_benchmark() -> ModuleType:
    path = ROOT / "benchmarks" / "lora_check.py"
    spec = importlib.util.spec_from_file_location("lora_check", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


lora_check = _load_benchmark()


class _FakeSequence:
    _next_id = 0

    def __init__(self, adapter_id):
        _FakeSequence._next_id += 1
        self.seq_id = _FakeSequence._next_id
        self.adapter_id = adapter_id
        self.status = SimpleNamespace(value="running")
        self.generated_ids: list[int] = []
        self.num_generated_tokens = 0


class _FakeEngine:
    def __init__(self):
        self.active: list[_FakeSequence] = []
        self.batches: list[list[str | None]] = []

    def add_request(self, request):
        sequence = _FakeSequence(request.adapter_id)
        self.active.append(sequence)
        return sequence

    def step(self):
        self.batches.append([sequence.adapter_id for sequence in self.active])
        for sequence in self.active:
            sequence.generated_ids = [1]
            sequence.num_generated_tokens = 1
            sequence.status.value = "finished"
        self.active = []


class WorkloadPlanTests(unittest.TestCase):
    def test_build_bench_plan_cycles_prompts_and_adapters(self):
        prompts = [[1, 2], [3, 4]]
        plan = lora_check.build_bench_plan(prompts, num_requests=5, adapter_ids=["a", "b"])
        self.assertEqual(
            plan,
            [
                ([1, 2], "a"),
                ([3, 4], "b"),
                ([1, 2], "a"),
                ([3, 4], "b"),
                ([1, 2], "a"),
            ],
        )
        # Prompt lists are copied so later mutation cannot alter the plan.
        plan[0][0].append(99)
        self.assertEqual(prompts[0], [1, 2])

    def test_build_bench_plan_single_base_adapter(self):
        plan = lora_check.build_bench_plan([[1]], num_requests=3, adapter_ids=[None])
        self.assertEqual(plan, [([1], None), ([1], None), ([1], None)])

    def test_group_plan_by_adapter_preserves_first_appearance_and_order(self):
        plan = [([1], "b"), ([2], "a"), ([3], "b"), ([4], None), ([5], "a")]
        groups = lora_check.group_plan_by_adapter(plan)
        self.assertEqual(
            groups,
            [
                ("b", [([1], "b"), ([3], "b")]),
                ("a", [([2], "a"), ([5], "a")]),
                (None, [([4], None)]),
            ],
        )

    def test_group_plan_by_adapter_handles_empty_plan(self):
        self.assertEqual(lora_check.group_plan_by_adapter([]), [])


class SerialBaselineTests(unittest.TestCase):
    def test_run_plan_keeps_alternating_adapters_in_one_batch(self):
        plan = [([1], "a"), ([2], "b"), ([3], "a"), ([4], "b")]
        engine = _FakeEngine()
        metrics = lora_check.run_plan(engine, plan, max_new_tokens=1, device="cpu")
        self.assertEqual(engine.batches, [["a", "b", "a", "b"]])
        self.assertEqual(metrics["output_tokens"], 4)
        self.assertEqual(metrics["median_ttft_ms"] is not None, True)

    def test_run_serial_per_adapter_runs_adapter_groups_one_after_another(self):
        plan = [([1], "a"), ([2], "b"), ([3], "a"), ([4], "b")]
        engine = _FakeEngine()
        metrics = lora_check.run_serial_per_adapter(
            engine, plan, max_new_tokens=1, device="cpu"
        )
        self.assertEqual(engine.batches, [["a", "a"], ["b", "b"]])
        self.assertEqual(metrics["output_tokens"], 4)
        self.assertIsNotNone(metrics["median_ttft_ms"])
        self.assertGreater(metrics["wall_seconds"], 0.0)

    def test_run_serial_per_adapter_base_only_is_one_batch(self):
        plan = [([1], None), ([2], None)]
        engine = _FakeEngine()
        metrics = lora_check.run_serial_per_adapter(
            engine, plan, max_new_tokens=1, device="cpu"
        )
        self.assertEqual(engine.batches, [[None, None]])
        self.assertEqual(metrics["output_tokens"], 2)


if __name__ == "__main__":
    unittest.main()
