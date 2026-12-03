"""The socket boundary: a failed connection surfaces as Disconnected (contract §1)."""

from __future__ import annotations

import socket
import unittest

import threepio
from threepio.transport import WebSocketTransport


def unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class TestWebSocketTransport(unittest.TestCase):
    def test_connection_failure_is_a_disconnected_error(self) -> None:
        with self.assertRaises(threepio.Disconnected):
            WebSocketTransport("127.0.0.1", unused_port(), timeout_s=0.5)

    def test_transport_protocol_is_satisfied(self) -> None:
        from threepio.transport import Transport

        self.assertTrue(hasattr(WebSocketTransport, "send_text"))
        self.assertTrue(hasattr(WebSocketTransport, "recv"))
        self.assertTrue(hasattr(WebSocketTransport, "close"))
        self.assertIsInstance(Transport, type)


if __name__ == "__main__":
    unittest.main()
