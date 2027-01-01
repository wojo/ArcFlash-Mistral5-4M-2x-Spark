"""Verify Prometheus host wall-time accounting metrics."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from http_server import _format_prometheus_metrics


MODEL = "test-model"
BATCHES = [str(i) for i in range(1, 16)] + ["16+"]
SCALAR_METRICS = {
    "gpu_prefill_us_total": "nemochonk_gpu_prefill_seconds_total",
    "gpu_idle_us_total": "nemochonk_gpu_idle_seconds_total",
    "gpu_overhead_us_total": "nemochonk_gpu_overhead_seconds_total",
    "graph_capture_us_total": "nemochonk_graph_capture_seconds_total",
}


class MetricsAccountingTest(unittest.TestCase):
    def format_metrics(self, health):
        return _format_prometheus_metrics(health, MODEL).splitlines()

    def sample_value(self, lines, metric, batch=None):
        labels = f'model_name="{MODEL}"'
        if batch is not None:
            labels += f',batch="{batch}"'
        prefix = f"{metric}{{{labels}}} "
        matches = [line for line in lines if line.startswith(prefix)]
        self.assertEqual(len(matches), 1)
        return matches[0][len(prefix):]

    def test_missing_keys_default_to_zero(self):
        lines = self.format_metrics({})
        for metric in SCALAR_METRICS.values():
            with self.subTest(metric=metric):
                self.assertEqual(float(self.sample_value(lines, metric)), 0.0)
        for batch in BATCHES:
            with self.subTest(batch=batch):
                value = self.sample_value(lines, "nemochonk_gpu_decode_seconds_total", batch)
                self.assertEqual(float(value), 0.0)
        self.assertEqual(self.sample_value(lines, "nemochonk_graph_capture_total"), "0")

    def test_all_decode_buckets_have_values_and_labels(self):
        decode_us = [1_000_000 + i for i in range(16)]
        lines = self.format_metrics({"gpu_decode_us_by_b": decode_us + [99_000_000]})
        metric = "nemochonk_gpu_decode_seconds_total"
        samples = [line for line in lines if line.startswith(metric + "{")]
        self.assertEqual(len(samples), 16)
        for i, batch in enumerate(BATCHES):
            with self.subTest(batch=batch):
                value = float(self.sample_value(lines, metric, batch))
                self.assertEqual(value, decode_us[i] / 1e6)

    def test_scalar_microseconds_are_converted_to_seconds(self):
        health = {
            "gpu_prefill_us_total": 1_234_567,
            "gpu_idle_us_total": 2_000_001,
            "gpu_overhead_us_total": 3_456_789,
            "graph_capture_us_total": 4_000_002,
        }
        lines = self.format_metrics(health)
        for key, metric in SCALAR_METRICS.items():
            with self.subTest(key=key):
                self.assertEqual(float(self.sample_value(lines, metric)), health[key] / 1e6)

    def test_truncated_decode_list_is_zero_padded(self):
        lines = self.format_metrics({"gpu_decode_us_by_b": [1_000_000, 2_500_000]})
        metric = "nemochonk_gpu_decode_seconds_total"
        self.assertEqual(float(self.sample_value(lines, metric, "1")), 1.0)
        self.assertEqual(float(self.sample_value(lines, metric, "2")), 2.5)
        for batch in BATCHES[2:]:
            with self.subTest(batch=batch):
                self.assertEqual(float(self.sample_value(lines, metric, batch)), 0.0)

    def test_graph_capture_count_is_an_integer_counter(self):
        lines = self.format_metrics({"graph_capture_count_total": 7})
        self.assertEqual(self.sample_value(lines, "nemochonk_graph_capture_total"), "7")
        self.assertIn("# TYPE nemochonk_graph_capture_total counter", lines)

    def test_copy_draft_proposed_counter(self):
        lines_default = self.format_metrics({})
        self.assertEqual(self.sample_value(lines_default, "nemochonk_copy_draft_proposed_total"), "0")
        lines = self.format_metrics({"copy_draft_proposed_total": 42, "copy_draft_accepted_total": 19})
        self.assertEqual(self.sample_value(lines, "nemochonk_copy_draft_proposed_total"), "42")
        self.assertEqual(self.sample_value(lines, "nemochonk_copy_draft_accepted_total"), "19")
        self.assertIn("# TYPE nemochonk_copy_draft_proposed_total counter", lines)

    def test_malformed_values_default_to_zero(self):
        for bad in (None, "bad", True, -5, float("inf"), float("nan")):
            with self.subTest(bad=bad):
                health = {key: bad for key in SCALAR_METRICS}
                health["graph_capture_count_total"] = bad
                lines = self.format_metrics(health)
                for metric in SCALAR_METRICS.values():
                    self.assertEqual(float(self.sample_value(lines, metric)), 0.0)
                self.assertEqual(self.sample_value(lines, "nemochonk_graph_capture_total"), "0")

        for bad_list in (None, 123, {}):
            with self.subTest(bad_list=bad_list):
                lines = self.format_metrics({"gpu_decode_us_by_b": bad_list})
                for batch in BATCHES:
                    self.assertEqual(
                        float(self.sample_value(lines, "nemochonk_gpu_decode_seconds_total", batch)),
                        0.0,
                    )

        lines = self.format_metrics({"gpu_decode_us_by_b": [None, "bad", -5, 1_000_000]})
        metric = "nemochonk_gpu_decode_seconds_total"
        self.assertEqual(float(self.sample_value(lines, metric, "1")), 0.0)
        self.assertEqual(float(self.sample_value(lines, metric, "2")), 0.0)
        self.assertEqual(float(self.sample_value(lines, metric, "3")), 0.0)
        self.assertEqual(float(self.sample_value(lines, metric, "4")), 1.0)

    def test_help_strings_clarify_host_wall_time_and_overlap(self):
        lines = self.format_metrics({})
        helps = {
            line.split()[2]: " ".join(line.split()[3:])
            for line in lines
            if line.startswith("# HELP ")
        }
        self.assertIn("host wall time", helps["nemochonk_gpu_prefill_seconds_total"])
        self.assertIn("not CUDA-event kernel time", helps["nemochonk_gpu_prefill_seconds_total"])
        self.assertIn("host wall time", helps["nemochonk_gpu_decode_seconds_total"])
        self.assertIn("not CUDA-event kernel time", helps["nemochonk_gpu_decode_seconds_total"])
        self.assertIn("host wall time", helps["nemochonk_gpu_idle_seconds_total"])
        self.assertIn("host wall time", helps["nemochonk_gpu_overhead_seconds_total"])
        self.assertIn("host wall time", helps["nemochonk_graph_capture_seconds_total"])
        self.assertIn("non-additive subset", helps["nemochonk_graph_capture_seconds_total"])


if __name__ == "__main__":
    unittest.main()
