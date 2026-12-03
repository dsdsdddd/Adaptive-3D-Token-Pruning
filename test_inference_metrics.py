"""Run without CUDA, model weights, or third-party packages."""

import ast
import gc
import importlib.util
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
import weakref


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("inference_metrics", ROOT / "utils/inference_metrics.py")
METRICS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(METRICS)


class FakeTensor:
    def __init__(self, shape, element_bytes=2):
        self.shape = shape
        self.element_bytes = element_bytes

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return self.element_bytes


def config(kv_heads=1):
    return SimpleNamespace(hidden_size=8, intermediate_size=16, num_attention_heads=2,
                           num_key_value_heads=kv_heads, num_hidden_layers=3)


def cache(lengths, beams=5, element_bytes=2):
    return tuple((FakeTensor((beams, 1, n, 4), element_bytes),
                  FakeTensor((beams, 1, n, 4), element_bytes)) for n in lengths)


def add_sample(collector, lengths=(100, 20, 20), beams=5, with_cache=True):
    collector.begin_sample()
    for idx, n in enumerate(lengths):
        collector.record_prefill_layer(idx, (beams, n, 8))
    collector.record_forward_cache(cache(lengths, beams) if with_cache else None, True)
    collector.record_forward_cache(cache([n + 2 for n in lengths], beams) if with_cache else None, False)
    collector.end_sample()


class AccountingTests(unittest.TestCase):
    def test_gqa_formula(self):
        self.assertEqual(METRICS.decoder_layer_flops(10, config()), 14720)

    def test_mha_formula(self):
        cfg = config(2)
        n, d, m = 10, 8, 16
        self.assertEqual(METRICS.decoder_layer_flops(n, cfg), 8*n*d*d + 4*n*n*d + 6*n*d*m)

    def test_mha_without_kv_head_field(self):
        cfg = config()
        del cfg.num_key_value_heads
        self.assertEqual(METRICS.decoder_layer_flops(10, cfg),
                         METRICS.decoder_layer_flops(10, config(2)))

    def test_cache_uses_actual_lengths_beams_and_dtype(self):
        self.assertEqual(METRICS.cache_nbytes(cache([100, 20, 20])), 5 * 2 * 4 * 140 * 2)
        self.assertEqual(METRICS.cache_nbytes(cache([100, 20, 20], element_bytes=4)),
                         5 * 2 * 4 * 140 * 4)

    def test_dynamic_cache(self):
        legacy = cache([100, 20, 20])
        dynamic = SimpleNamespace(key_cache=[p[0] for p in legacy], value_cache=[p[1] for p in legacy])
        self.assertEqual(METRICS.cache_nbytes(dynamic), METRICS.cache_nbytes(legacy))

    def test_missing_cache_is_not_zero(self):
        self.assertIsNone(METRICS.cache_nbytes(None))
        with self.assertRaises(TypeError):
            METRICS.cache_nbytes(object())

    def test_disabled_collector(self):
        collector = METRICS.InferenceMetrics(config())
        add_sample(collector)
        self.assertEqual(collector.samples, 0)
        self.assertFalse(collector.active)

    def test_pruned_layers_and_beams(self):
        collector = METRICS.InferenceMetrics(config())
        collector.enabled = True
        add_sample(collector)
        expected = sum(METRICS.decoder_layer_flops(n, config()) for n in [100, 20, 20])
        self.assertEqual(collector.prefill_flops_sum, expected)
        self.assertEqual(collector.prefill_flops_with_beams_sum, 5 * expected)
        self.assertEqual(collector.layer_token_sums, [100, 20, 20])
        self.assertEqual(collector.prefill_kv_bytes_sum, METRICS.cache_nbytes(cache([100, 20, 20])))
        self.assertEqual(collector.peak_kv_bytes_max, METRICS.cache_nbytes(cache([102, 22, 22])))

    def test_layer_zero_pruning(self):
        collector = METRICS.InferenceMetrics(config())
        collector.enabled = True
        add_sample(collector, (20, 20, 20))
        self.assertEqual(collector.prefill_flops_sum, 3 * METRICS.decoder_layer_flops(20, config()))

    def test_decode_not_counted_as_prefill(self):
        collector = METRICS.InferenceMetrics(config())
        collector.enabled = True
        collector.begin_sample()
        for idx in range(3):
            collector.record_prefill_layer(idx, (5, 20, 8))
        collector.record_forward_cache(cache([20]*3), True)
        collector.record_prefill_layer(0, (5, 1, 8))
        collector.record_forward_cache(cache([21]*3), False)
        collector.end_sample()
        self.assertEqual(collector.prefill_flops_sum, 3 * METRICS.decoder_layer_flops(20, config()))

    def test_incomplete_or_duplicate_prefill_rejected(self):
        collector = METRICS.InferenceMetrics(config())
        collector.enabled = True
        collector.begin_sample()
        with self.assertRaises(RuntimeError):
            collector.begin_sample()
        collector.record_prefill_layer(0, (5, 20, 8))
        with self.assertRaises(RuntimeError):
            collector.record_prefill_layer(0, (5, 20, 8))
        with self.assertRaises(RuntimeError):
            collector.end_sample()

    def test_cache_tensors_not_retained(self):
        collector = METRICS.InferenceMetrics(config())
        collector.enabled = True
        collector.begin_sample()
        for idx in range(3):
            collector.record_prefill_layer(idx, (5, 20, 8))
        tensors = cache([20]*3)
        ref = weakref.ref(tensors[0][0])
        collector.record_forward_cache(tensors, True)
        collector.end_sample()
        del tensors
        gc.collect()
        self.assertIsNone(ref())

    def test_rank_weighted_mean_and_max_memory(self):
        first, second = [METRICS.InferenceMetrics(config()) for _ in range(2)]
        first.enabled = second.enabled = True
        add_sample(first, (100, 20, 20))
        add_sample(second, (100, 30, 30))
        add_sample(second, (100, 30, 30))
        summary = METRICS.summarize_inference_metrics([
            first.rank_record(0, 2_000_000_000, 3_000_000_000),
            second.rank_record(1, 3_000_000_000, 4_000_000_000),
        ])
        self.assertEqual(summary["samples"], 3)
        self.assertEqual(summary["PEAK_ALLOCATED_GB"], 3)
        self.assertEqual(summary["PEAK_RESERVED_GB"], 4)
        expected = (first.prefill_flops_sum + second.prefill_flops_sum) / 3 / 1e12
        self.assertEqual(summary["LLM_PREFILL_TFLOPS"], expected)
        self.assertEqual(summary["avg_prefill_tokens_by_layer"], [100, 80/3, 80/3])
        self.assertEqual(summary["prefill_batch_sizes"], [5])
        json.dumps(summary, allow_nan=False)

    def test_mean_of_flops_not_flops_of_mean_length(self):
        collector = METRICS.InferenceMetrics(config())
        collector.enabled = True
        add_sample(collector, (10, 10, 10))
        add_sample(collector, (30, 30, 30))
        self.assertGreater(collector.prefill_flops_sum / 2, 3 * METRICS.decoder_layer_flops(20, config()))

    def test_empty_profile_is_json_null(self):
        collector = METRICS.InferenceMetrics(config())
        summary = METRICS.summarize_inference_metrics([collector.rank_record(0)])
        for key in ["LLM_PREFILL_TFLOPS", "PREFILL_KV_MB", "PEAK_KV_MB", "PEAK_ALLOCATED_GB"]:
            self.assertIsNone(summary[key])
        json.dumps(summary, allow_nan=False)

    def test_missing_kv_still_reports_flops(self):
        collector = METRICS.InferenceMetrics(config())
        collector.enabled = True
        add_sample(collector, with_cache=False)
        summary = METRICS.summarize_inference_metrics([collector.rank_record(0)])
        self.assertGreater(summary["LLM_PREFILL_TFLOPS"], 0)
        self.assertIsNone(summary["PREFILL_KV_MB"])



if __name__ == "__main__":
    unittest.main()
