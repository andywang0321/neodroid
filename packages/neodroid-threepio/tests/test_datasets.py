"""Dataset helpers over the station's HTTP dataset service."""

from __future__ import annotations

import socket
import tempfile
import unittest
from pathlib import Path

import threepio

from . import support
from .dataset_service_support import ARCHIVE, ENTRY, FakeDatasetServer


def manifest_for(port: int) -> dict:
    manifest = support.manifest_dict()
    manifest["recording"] = {"formats": ["v2.1", "v3.0"], "datasets_port": port}
    return manifest


def robot_for(port: int) -> threepio.Robot:
    return support.make_robot(support.ScriptedTransport([support.welcome_message(manifest_for(port))]))


class DatasetHTTPTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.service = FakeDatasetServer()
        self.port = self.service.start()
        self.addCleanup(self.service.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def robot(self) -> threepio.Robot:
        return robot_for(self.port)

    def tmp_path(self) -> Path:
        return Path(self.tmp.name)


class TestDatasetList(DatasetHTTPTestCase):
    def test_lists_the_service_entries(self) -> None:
        with self.robot() as robot:
            datasets = robot.datasets()
        self.assertEqual(datasets, [ENTRY])
        self.assertEqual(self.service.requests, [("GET", "/datasets")])

    def test_list_returns_an_empty_catalog(self) -> None:
        self.service.entries = []
        with self.robot() as robot:
            self.assertEqual(robot.datasets(), [])

    def test_a_json_error_body_becomes_a_dataset_error(self) -> None:
        self.service.overrides[("GET", "/datasets")] = (500, "application/json", b'{"error": "root unreadable"}')
        with self.robot() as robot, self.assertRaises(threepio.DatasetError) as caught:
            robot.datasets()
        self.assertEqual(caught.exception.status, 500)
        self.assertEqual(caught.exception.message, "root unreadable")

    def test_a_non_json_error_body_becomes_a_dataset_error(self) -> None:
        self.service.overrides[("GET", "/datasets")] = (503, "text/html", b"<h1>unavailable</h1>")
        with self.robot() as robot, self.assertRaises(threepio.DatasetError) as caught:
            robot.datasets()
        self.assertEqual(caught.exception.status, 503)
        self.assertIn("HTTP 503", caught.exception.message)

    def test_a_malformed_success_body_is_a_protocol_error(self) -> None:
        for body in (b"not json", b'{"datasets": {}}', b'{"datasets": [1]}'):
            with self.subTest(body=body):
                self.service.overrides[("GET", "/datasets")] = (200, "application/json", body)
                with self.robot() as robot, self.assertRaises(threepio.ProtocolError):
                    robot.datasets()

    def test_connection_failure_is_a_disconnected_error(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        with robot_for(port) as robot, self.assertRaises(threepio.Disconnected):
            robot.datasets()

    def test_port_zero_means_no_dataset_service(self) -> None:
        manifest = manifest_for(0)
        manifest["capabilities"] = ["reset", "step", "spec"]
        manifest["recording"] = {"formats": [], "datasets_port": 0}
        transport = support.ScriptedTransport([support.welcome_message(manifest)])
        dest = self.tmp_path() / "x.tar.gz"
        with support.make_robot(transport) as robot:
            calls = (
                lambda: robot.datasets(),
                lambda: robot.delete_dataset("pick-block"),
                lambda: robot.download_dataset("pick-block", dest),
            )
            for call in calls:
                with self.subTest(call=call), self.assertRaises(threepio.DatasetError) as caught:
                    call()
                self.assertIsNone(caught.exception.status)
                self.assertIn("datasets_port", caught.exception.message)
        self.assertEqual(self.service.requests, [])
        self.assertFalse(dest.exists())


class TestDatasetDownload(DatasetHTTPTestCase):
    def test_download_streams_the_archive_to_a_file_path(self) -> None:
        destination = self.tmp_path() / "archives" / "pick-block.tar.gz"
        with self.robot() as robot:
            result = robot.download_dataset("pick-block", destination)
        self.assertEqual(result, destination)
        self.assertEqual(destination.read_bytes(), ARCHIVE)
        self.assertEqual(self.service.requests, [("GET", "/datasets/pick-block/download")])

    def test_download_to_an_existing_directory_uses_the_dataset_name(self) -> None:
        with self.robot() as robot:
            result = robot.download_dataset("pick-block", str(self.tmp_path()))
        self.assertEqual(result, self.tmp_path() / "pick-block.tar.gz")
        self.assertEqual(result.read_bytes(), ARCHIVE)

    def test_a_missing_dataset_is_a_dataset_error_and_leaves_no_file(self) -> None:
        destination = self.tmp_path() / "missing.tar.gz"
        with self.robot() as robot, self.assertRaises(threepio.DatasetError) as caught:
            robot.download_dataset("missing", destination)
        self.assertEqual(caught.exception.status, 404)
        self.assertIn("missing", caught.exception.message)
        self.assertFalse(destination.exists())
        self.assertEqual(list(self.tmp_path().iterdir()), [])

    def test_an_http_error_json_body_becomes_a_dataset_error(self) -> None:
        override = (400, "application/json", b'{"error": "invalid dataset name"}')
        self.service.overrides[("GET", "/datasets/pick-block/download")] = override
        with self.robot() as robot, self.assertRaises(threepio.DatasetError) as caught:
            robot.download_dataset("pick-block", self.tmp_path() / "x.tar.gz")
        self.assertEqual((caught.exception.status, caught.exception.message), (400, "invalid dataset name"))

    def test_an_interrupted_stream_is_disconnected_and_cleans_up(self) -> None:
        self.service.short_read = True
        destination = self.tmp_path() / "pick-block.tar.gz"
        with self.robot() as robot, self.assertRaises(threepio.Disconnected):
            robot.download_dataset("pick-block", destination)
        self.assertFalse(destination.exists())
        self.assertEqual(list(self.tmp_path().iterdir()), [])

    def test_invalid_names_are_rejected_before_any_request(self) -> None:
        bad_names = ("", ".hidden", "-start", "a/b", "../escape", "a b", "pick?block")
        with self.robot() as robot:
            for name in bad_names:
                with self.subTest(name=name), self.assertRaises(threepio.ProtocolError):
                    robot.download_dataset(name, self.tmp_path() / "x.tar.gz")
                with self.subTest(name=name), self.assertRaises(threepio.ProtocolError):
                    robot.delete_dataset(name)
        self.assertEqual(self.service.requests, [])


class TestDatasetDelete(DatasetHTTPTestCase):
    def test_delete_removes_the_dataset_and_returns_the_reply(self) -> None:
        with self.robot() as robot:
            data = robot.delete_dataset("pick-block")
        self.assertEqual(data, {"deleted": "pick-block"})
        self.assertNotIn("pick-block", self.service.archives)
        self.assertEqual(self.service.requests, [("DELETE", "/datasets/pick-block")])

    def test_deleting_a_missing_dataset_is_a_dataset_error(self) -> None:
        with self.robot() as robot, self.assertRaises(threepio.DatasetError) as caught:
            robot.delete_dataset("missing")
        self.assertEqual(caught.exception.status, 404)
        self.assertIn("missing", caught.exception.message)

    def test_an_http_error_json_body_becomes_a_dataset_error(self) -> None:
        self.service.overrides[("DELETE", "/datasets/pick-block")] = (400, "application/json", b'{"error": "bad name"}')
        with self.robot() as robot, self.assertRaises(threepio.DatasetError) as caught:
            robot.delete_dataset("pick-block")
        self.assertEqual((caught.exception.status, caught.exception.message), (400, "bad name"))

    def test_delete_reply_must_confirm_the_name(self) -> None:
        override = (200, "application/json", b'{"deleted": "other"}')
        self.service.overrides[("DELETE", "/datasets/pick-block")] = override
        with self.robot() as robot, self.assertRaises(threepio.ProtocolError):
            robot.delete_dataset("pick-block")


if __name__ == "__main__":
    unittest.main()
