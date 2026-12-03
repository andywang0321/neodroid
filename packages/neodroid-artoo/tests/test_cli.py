"""The ``python -m artoo.mock`` command surface and clean shutdown (contract §11)."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import unittest

from tests.support import free_port

STARTUP_TIMEOUT_S = 10.0


def wait_for_port(port: int, timeout_s: float = STARTUP_TIMEOUT_S) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.05)
    raise AssertionError(f"mock station did not open port {port} within {timeout_s} s")


def command(port: int) -> list[str]:
    return [sys.executable, "-m", "artoo.mock", "--host", "127.0.0.1", "--port", str(port)]


class TestCommandLine(unittest.TestCase):
    def test_starts_serving_and_exits_cleanly_on_sigterm(self) -> None:
        port = free_port()
        process = subprocess.Popen(
            command(port),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            wait_for_port(port)
            self.assertIsNone(process.poll())
        finally:
            process.terminate()
            stdout, stderr = process.communicate(timeout=STARTUP_TIMEOUT_S)
        self.assertEqual(process.returncode, 0)
        self.assertEqual(stdout, b"")
        self.assertIn(b"artoo-mock", stderr)

    def test_invalid_config_exits_with_a_diagnostic(self) -> None:
        completed = subprocess.run(command(0), capture_output=True, timeout=STARTUP_TIMEOUT_S)
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(completed.stdout, b"")
        self.assertIn(b"port", completed.stderr)


if __name__ == "__main__":
    unittest.main()
