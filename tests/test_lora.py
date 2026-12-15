"""LoRA loader and pure-PyTorch multi-LoRA reference tests (M3, Windows-testable)."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from safetensors.torch import save_file

    from engine.cache.adapter_pool import AdapterPool, AdapterPoolError
    from engine.model.lora import (
        MultiLoRALinear,
        install_lora_adapters,
        load_lora_adapter,
        lora_slot_context,
        multi_lora_linear,
    )

    try:
        from tests.tiny_model import make_tiny_model
    except ImportError:
        from tiny_model import make_tiny_model

    HAS_DEPS = True
except ImportError:  # pragma: no cover
    HAS_DEPS = False

_LEAVES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
_Q_PROJ = "model.layers.0.self_attn.q_proj"


def _shape_for_leaf(leaf: str) -> tuple[int, int]:
    # tiny_model: hidden=64, intermediate=128, num_heads=4, num_kv_heads=2, head_dim=16
    if leaf in ("mlp.gate_proj", "mlp.up_proj"):
        return 64, 128
    if leaf == "mlp.down_proj":
        return 128, 64
    if leaf in ("self_attn.k_proj", "self_attn.v_proj"):
        return 64, 32
    return 64, 64


def _make_adapter_weights(rank: int = 4, layers: int = 2, *, seed: int = 0, spread: float = 0.2):
    generator = torch.Generator().manual_seed(seed)
    weights = {}
    for layer in range(layers):
        for leaf in _LEAVES:
            in_features, out_features = _shape_for_leaf(leaf)
            a = torch.randn(rank, in_features, generator=generator) * spread
            b = torch.randn(out_features, rank, generator=generator) * spread
            weights[f"model.layers.{layer}.{leaf}"] = (a, b)
    return weights


def _write_peft_adapter(
    directory: Path,
    weights,
    *,
    rank: int,
    alpha: float,
    extra_state=None,
    default_adapter_names: bool = False,
    prefix: bool = True,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    }
    (directory / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    state = {}
    for module_name, (a, b) in weights.items():
        prefix_part = "base_model.model." if prefix else ""
        suffix = "weight" if not default_adapter_names else "default.weight"
        state[f"{prefix_part}{module_name}.lora_A.{suffix}"] = a.contiguous()
        state[f"{prefix_part}{module_name}.lora_B.{suffix}"] = b.contiguous()
    if extra_state:
        state.update(extra_state)
    save_file(state, str(directory / "adapter_model.safetensors"))


@unittest.skipUnless(HAS_DEPS, "torch/transformers/safetensors not installed")
class TestLoRALoader(unittest.TestCase):
    def test_load_peft_adapter(self):
        weights = {_Q_PROJ: (torch.randn(4, 64), torch.randn(64, 4))}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "my-adapter"
            _write_peft_adapter(
                directory,
                weights,
                rank=4,
                alpha=8.0,
                extra_state={"modules_to_save.weight": torch.zeros(2)},
            )
            adapter = load_lora_adapter(directory)
            self.assertEqual(adapter.adapter_id, "my-adapter")
            self.assertEqual(adapter.rank, 4)
            self.assertEqual(adapter.alpha, 8.0)
            self.assertEqual(adapter.scale, 2.0)
            self.assertEqual(set(adapter.weights), set(weights))
            self.assertEqual(adapter.target_modules[:2], ("q_proj", "k_proj"))
            for module_name, (a, b) in weights.items():
                loaded_a, loaded_b = adapter.weights[module_name]
                self.assertTrue(torch.equal(loaded_a, a))
                self.assertTrue(torch.equal(loaded_b, b))
                self.assertEqual(loaded_a.dtype, torch.float32)

    def test_load_accepts_default_adapter_names_and_unprefixed_keys(self):
        weights = {_Q_PROJ: (torch.randn(2, 64), torch.randn(64, 2))}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "adapter"
            _write_peft_adapter(
                directory,
                weights,
                rank=2,
                alpha=4.0,
                default_adapter_names=True,
                prefix=False,
            )
            adapter = load_lora_adapter(directory, adapter_id="explicit", dtype=torch.float16)
            self.assertEqual(adapter.adapter_id, "explicit")
            loaded_a, _ = adapter.weights[_Q_PROJ]
            self.assertEqual(loaded_a.dtype, torch.float16)

    def test_missing_and_invalid_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                load_lora_adapter(root / "does-not-exist")

            no_config = root / "no-config"
            no_config.mkdir()
            with self.assertRaises(FileNotFoundError):
                load_lora_adapter(no_config)

            no_weights = root / "no-weights"
            no_weights.mkdir()
            (no_weights / "adapter_config.json").write_text(
                json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8"
            )
            with self.assertRaises(FileNotFoundError):
                load_lora_adapter(no_weights)

            # Config says rank 2 but tensors have rank 4.
            bad_rank = root / "bad-rank"
            _write_peft_adapter(
                bad_rank,
                {_Q_PROJ: (torch.randn(4, 64), torch.randn(64, 4))},
                rank=2,
                alpha=4.0,
            )
            with self.assertRaises(ValueError):
                load_lora_adapter(bad_rank)

            # Only lora_A present.
            missing_b = root / "missing-b"
            missing_b.mkdir()
            (missing_b / "adapter_config.json").write_text(
                json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8"
            )
            save_file(
                {f"base_model.model.{_Q_PROJ}.lora_A.weight": torch.randn(2, 64)},
                str(missing_b / "adapter_model.safetensors"),
            )
            with self.assertRaises(ValueError):
                load_lora_adapter(missing_b)


@unittest.skipUnless(HAS_DEPS, "torch not installed")
class TestMultiLoRAReference(unittest.TestCase):
    def setUp(self):
        self.pool = AdapterPool(2, rank=2, device="cpu", dtype=torch.float32)
        # A is rank 2, maps the first two input dims to the first two output dims.
        self.a = {
            _Q_PROJ: (
                torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
                torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            )
        }
        # B picks the last two input dims and doubles them.
        self.b = {
            _Q_PROJ: (
                torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
                torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]),
            )
        }
        self.pool.register("a", self.a, rank=2, alpha=4.0)  # scale 2
        self.pool.register("b", self.b, rank=2, alpha=6.0)  # scale 3
        self.slot_a = self.pool.acquire("a")
        self.slot_b = self.pool.acquire("b")
        self.x = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        self.base_out = torch.arange(15, dtype=torch.float32).reshape(5, 3)

    def _manual(self, slot_ids):
        result = self.base_out.clone()
        for idx, slot in enumerate(slot_ids):
            if slot < 0:
                continue
            adapter = self.a if slot == self.slot_a else self.b
            a, b = adapter[_Q_PROJ]
            scale = 2.0 if slot == self.slot_a else 3.0
            result[idx] += scale * ((self.x[idx] @ a.t()) @ b.t())
        return result

    def test_mixed_slots_and_base_tokens(self):
        base_before = self.base_out.clone()
        slot_ids = [-1, self.slot_a, self.slot_b, self.slot_a, -1]
        out = multi_lora_linear(self.x, self.base_out, self.pool, _Q_PROJ, slot_ids)
        expected = self._manual(slot_ids)
        self.assertTrue(torch.allclose(out, expected, atol=1e-6, rtol=1e-6))
        # Base-only token positions keep the base output exactly.
        self.assertTrue(torch.equal(out[0], self.base_out[0]))
        self.assertTrue(torch.equal(out[4], self.base_out[4]))
        # The base tensor is not modified in place.
        self.assertTrue(torch.equal(self.base_out, base_before))

    def test_all_base_tokens(self):
        out = multi_lora_linear(self.x, self.base_out, self.pool, _Q_PROJ, [-1] * 5)
        self.assertTrue(torch.equal(out, self.base_out))

    def test_validation_and_non_resident_slot(self):
        with self.assertRaises(ValueError):
            multi_lora_linear(self.x, self.base_out, self.pool, _Q_PROJ, [0, 1])
        with self.assertRaises(ValueError):
            multi_lora_linear(self.x, self.base_out, self.pool, _Q_PROJ, [-2, 0, 0, 1, 1])
        self.pool.release("a")
        self.pool.release("b")
        self.assertEqual(self.pool.evict_idle(), 2)
        with self.assertRaises(AdapterPoolError):
            multi_lora_linear(self.x, self.base_out, self.pool, _Q_PROJ, [0, 0, 0, 0, 0])


@unittest.skipUnless(HAS_DEPS, "torch/transformers/safetensors not installed")
class TestMultiLoRAModelParity(unittest.TestCase):
    def test_mixed_batch_matches_merged_weights_per_adapter(self):
        base = make_tiny_model(seed=7)
        base_ref = copy.deepcopy(base)

        weights_a = _make_adapter_weights(rank=4, layers=2, seed=11)
        weights_b = _make_adapter_weights(rank=4, layers=2, seed=22)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_peft_adapter(root / "a", weights_a, rank=4, alpha=8.0)
            _write_peft_adapter(root / "b", weights_b, rank=4, alpha=4.0)
            adapter_a = load_lora_adapter(root / "a", adapter_id="a")
            adapter_b = load_lora_adapter(root / "b", adapter_id="b")

        pool = AdapterPool(2, rank=4, device="cpu", dtype=torch.float32)
        for adapter in (adapter_a, adapter_b):
            pool.register(
                adapter.adapter_id,
                adapter.weights,
                rank=adapter.rank,
                alpha=adapter.alpha,
            )
        slot_a = pool.acquire("a")
        slot_b = pool.acquire("b")
        self.assertEqual(len(weights_a), 14)
        self.assertEqual(len(weights_b), 14)

        def merged_reference(adapter):
            ref = copy.deepcopy(base_ref)
            state = {key: value.clone() for key, value in ref.state_dict().items()}
            for module_name, (a, b) in adapter.weights.items():
                weight_key = f"{module_name}.weight"
                delta = adapter.scale * (b @ a)
                state[weight_key] = state[weight_key] + delta.to(state[weight_key].dtype)
            ref.load_state_dict(state)
            ref.eval()
            return ref

        ref_a = merged_reference(adapter_a)
        ref_b = merged_reference(adapter_b)

        installed = install_lora_adapters(base, pool)
        self.assertEqual(len(installed), 14)
        self.assertIsInstance(base.get_submodule(_Q_PROJ), MultiLoRALinear)
        self.assertIsInstance(
            base.get_submodule("model.layers.1.mlp.down_proj"), MultiLoRALinear
        )
        base.eval()

        seq_a = [3, 9, 27, 41, 58]
        seq_b = [12, 77]
        seq_base = [5, 15, 25]
        input_ids = torch.tensor(
            [seq_a, [0, 0, 0] + seq_b, [0, 0] + seq_base], dtype=torch.long
        )
        attention_mask = torch.tensor(
            [[1, 1, 1, 1, 1], [0, 0, 0, 1, 1], [0, 0, 1, 1, 1]], dtype=torch.long
        )
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)
        flat_slots = [slot_a] * 5 + [-1, -1, -1, slot_b, slot_b] + [-1] * 5

        def last_logits(ref, tokens):
            ids = torch.tensor([tokens], dtype=torch.long)
            return ref(input_ids=ids, use_cache=False).logits[0]

        with torch.no_grad():
            with lora_slot_context(flat_slots):
                mixed = base(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                ).logits
            ref_a_logits = last_logits(ref_a, seq_a)
            ref_b_logits = last_logits(ref_b, seq_b)
            ref_base_logits = last_logits(base_ref, seq_base)
            ref_base_on_a_logits = last_logits(base_ref, seq_a)

        self.assertTrue(torch.allclose(mixed[0], ref_a_logits, atol=1e-4, rtol=1e-4))
        self.assertTrue(
            torch.allclose(mixed[1, 3:5], ref_b_logits, atol=1e-4, rtol=1e-4)
        )
        self.assertTrue(
            torch.allclose(mixed[2, 2:5], ref_base_logits, atol=1e-4, rtol=1e-4)
        )
        # Sanity: the adapters visibly change the logits.
        self.assertFalse(torch.allclose(ref_a_logits, ref_base_on_a_logits, atol=1e-6))
        self.assertEqual(
            int(mixed[0, -1].argmax()), int(ref_a_logits[-1].argmax())
        )
        self.assertEqual(
            int(mixed[1, -1].argmax()), int(ref_b_logits[-1].argmax())
        )

        # Wrong per-token slot count fails loudly instead of silently misaligning.
        with self.assertRaises(ValueError):
            with lora_slot_context([slot_a] * 3):
                base(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                )

        pool.release("a")
        pool.release("b")
        self.assertEqual(pool.evict_idle(), 2)


if __name__ == "__main__":
    unittest.main()
