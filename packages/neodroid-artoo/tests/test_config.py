"""MockConfig validation: a configuration problem is a value, not an exception."""

from __future__ import annotations

import unittest
from dataclasses import replace

from artoo.config import MockConfig, config_problems

BAD_RATES = (0.0, -1.0, float("inf"), float("nan"))
BAD_PORTS = (0, -1, 65536)
BAD_SIZES = (0, -5)
BAD_TIMEOUTS = (0.0, -0.5, float("inf"), float("nan"))


class TestDefaultConfig(unittest.TestCase):
    def test_default_config_is_valid(self) -> None:
        self.assertEqual(config_problems(MockConfig()), [])

    def test_problems_are_a_list(self) -> None:
        self.assertIsInstance(config_problems(replace(MockConfig(), port=0)), list)


class TestRateProblems(unittest.TestCase):
    def test_rate_must_be_finite_and_positive(self) -> None:
        for rate_hz in BAD_RATES:
            with self.subTest(rate_hz=rate_hz):
                problems = config_problems(replace(MockConfig(), rate_hz=rate_hz))
                self.assertTrue(any("rate" in problem for problem in problems), problems)


class TestPortProblems(unittest.TestCase):
    def test_port_must_be_a_tcp_port(self) -> None:
        for port in BAD_PORTS:
            with self.subTest(port=port):
                problems = config_problems(replace(MockConfig(), port=port))
                self.assertTrue(any("port" in problem for problem in problems), problems)

    def test_boolean_port_is_not_accepted(self) -> None:
        problems = config_problems(replace(MockConfig(), port=True))
        self.assertTrue(any("port" in problem for problem in problems), problems)


class TestImageProblems(unittest.TestCase):
    def test_dimensions_must_be_positive(self) -> None:
        for image_width in BAD_SIZES:
            with self.subTest(image_width=image_width):
                problems = config_problems(replace(MockConfig(), image_width=image_width))
                self.assertTrue(any("width" in problem for problem in problems), problems)
        for image_height in BAD_SIZES:
            with self.subTest(image_height=image_height):
                problems = config_problems(replace(MockConfig(), image_height=image_height))
                self.assertTrue(any("height" in problem for problem in problems), problems)


class TestTimeoutProblems(unittest.TestCase):
    def test_action_timeout_must_be_finite_and_positive(self) -> None:
        for action_timeout_s in BAD_TIMEOUTS:
            with self.subTest(action_timeout_s=action_timeout_s):
                problems = config_problems(replace(MockConfig(), action_timeout_s=action_timeout_s))
                self.assertTrue(any("timeout" in problem for problem in problems), problems)


class TestHostProblems(unittest.TestCase):
    def test_host_must_be_non_empty(self) -> None:
        problems = config_problems(replace(MockConfig(), host=""))
        self.assertTrue(any("host" in problem for problem in problems), problems)


if __name__ == "__main__":
    unittest.main()
