"""Synthetic offline measurement contracts. No device or broker."""

import json
import subprocess
import sys
import unittest

from gpu_bridge.routing.warm_report import assess, release_gate, review


def phase():
    return [
        dict(native_ns=100, total_ns=60, baseline_cpu_ns=75, cpu_ns=50,
             physical=True, verified=True, order=i % 2)
        for i in range(30)
    ]


def sessions():
    return [dict(id=f"private-case-{i}", safe=True, cold=phase(), warm=phase())
            for i in range(3)]


class Qualification(unittest.TestCase):
    def cli(self, data, code):
        p = subprocess.run(
            [sys.executable, "-B", "gpu-bridge", "assess"], input=data,
            capture_output=True, timeout=5,
        )
        self.assertEqual(p.returncode, code, p.stderr[:200])
        self.assertNotIn(b"private-case", p.stdout + p.stderr)
        self.assertNotIn(b"Traceback", p.stderr)
        if code == 2:
            self.assertFalse(p.stdout)
            return None
        return json.loads(p.stdout)

    def test_cli_summarizes_each_phase_without_echoing_labels(self):
        cases = sessions()
        out = self.cli(json.dumps({"sessions": cases}).encode(), 0)
        self.assertTrue(out["eligible"])
        self.assertEqual(len(out["sessions"]), 3)
        self.assertEqual(out["sessions"][2]["cold"]["wins"], 30)
        cases[1]["warm"][2]["physical"] = False
        out = self.cli(json.dumps({"sessions": cases}).encode(), 1)
        self.assertFalse(out["eligible"])
        self.assertIn("unverified-or-nonphysical", out["sessions"][1]["warm"]["reasons"])

    def test_cli_rejects_duplicate_fields_wrong_envelopes_and_large_input(self):
        for data in (b'{"sessions":[],"sessions":[]}', b'{"other":"private-case"}',
                     b'{"sessions":[{"safe":false,"safe":true}]}', b'{',
                     b'{"sessions":[]}' + b' ' * (4 << 20)):
            self.cli(data, 2)

    def test_nonstandard_numbers_are_framing_errors_not_failed_evidence(self):
        for data in (b'{"sessions":NaN}', b'{"sessions":[Infinity]}',
                     b'{"sessions":[{"cold":[{"total_ns":-1e999}]}]}',
                     b'{"sessions":[{"cold":[{"total_ns":-Infinity}]}]}'):
            with self.subTest(data=data):
                self.cli(data, 2)
        # A quoted label is valid JSON, even when the name resembles a number.
        cases = sessions()
        cases[0]["id"] = "NaN"
        self.cli(json.dumps({"sessions": cases}).encode(), 0)

    def test_one_order_cannot_carry_the_other(self):
        cases = sessions()
        phase_rows = cases[0]["warm"]
        for row in phase_rows:
            row["total_ns"] = 95 if row["order"] else 50
        # Pooled median 72.5 vs 100, p95 95 vs 100, yet no strong wins
        # when routed runs first. One more win passes pooled majority only.
        phase_rows[1]["total_ns"] = 50
        report = review(cases)
        self.assertFalse(release_gate(cases))
        self.assertEqual(report["sessions"][0]["warm"]["reasons"], ["order-bias"])
        self.assertEqual(report["sessions"][0]["warm"]["wins"], 16)
        self.assertTrue(report["sessions"][0]["cold"]["eligible"])

    def test_paired_wins_and_exact_integer_thresholds(self):
        rows = phase()
        for row in rows:
            row.update(native_ns=5 * (1 << 59), total_ns=4 * (1 << 59))
        self.assertFalse(assess(rows)["eligible"])
        for row in rows:
            row["total_ns"] -= 1
        self.assertTrue(assess(rows)["eligible"])
        for row in rows[:15]:
            row["total_ns"] += 1
        self.assertIn("paired-wins", assess(rows)["reasons"])

    def test_tail_and_cpu_regressions_are_reported_together(self):
        rows = phase()
        rows[0].update(total_ns=110, cpu_ns=1000)
        rows[1]["total_ns"] = 101
        result = assess(rows)
        self.assertEqual(result["routed_p95_ns"], 101)
        self.assertEqual(set(result["reasons"]), {"p95", "cpu-time"})

    def test_invalid_evidence_fails_closed(self):
        for rows in (None, {}, [None] * 30, phase()[:29], phase() * 334):
            self.assertFalse(assess(rows)["eligible"])
        for key, value in (("order", True), ("order", 1), ("cpu_ns", 0),
                           ("native_ns", True), ("total_ns", 1 << 63),
                           ("verified", 1), ("backend", "pocl")):
            cases = sessions()
            cases[0]["cold"][0][key] = value
            self.assertFalse(release_gate(cases))
        cases = sessions()
        cases[1]["id"] = " " + cases[0]["id"]
        self.assertFalse(release_gate(cases))
        self.assertNotIn("private-case", str(review(cases)))
