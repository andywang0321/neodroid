"""The dataset HTTP service over a real socket: list, download, delete, safety, lifecycle."""

from __future__ import annotations

import io
import json
import socket
import tarfile
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from artoo.recording.service import DatasetService

from tests.dataset_fixtures import write_dataset


def _call(url: str, method: str = "GET") -> tuple[int, dict[str, str], bytes]:
    try:
        with urlopen(Request(url, method=method), timeout=5.0) as response:
            headers = {key.lower(): value for key, value in response.headers.items()}
            return response.status, headers, response.read()
    except HTTPError as error:
        headers = {key.lower(): value for key, value in error.headers.items()}
        return error.code, headers, error.read()


class DatasetServiceCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "datasets"
        self.root.mkdir()
        write_dataset(self.root, "alpha", "v2.1", tasks=("pick up the block",))
        write_dataset(self.root, "beta", "v3.0", episodes=2, frames=10, payload_bytes=200_000)
        self.service = DatasetService(self.root, "127.0.0.1", 0)
        self.service.start()
        self.addCleanup(self.service.stop)
        self.base = f"http://127.0.0.1:{self.service.port}"

    def get(self, path: str) -> tuple[int, dict[str, str], bytes]:
        return _call(self.base + path)

    def delete(self, path: str) -> tuple[int, dict[str, str], bytes]:
        return _call(self.base + path, method="DELETE")


class TestListAndDownload(DatasetServiceCase):
    def test_list_returns_the_summaries(self) -> None:
        status, headers, body = self.get("/datasets")
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "application/json")
        datasets = json.loads(body)["datasets"]
        self.assertEqual([item["name"] for item in datasets], ["alpha", "beta"])
        alpha = datasets[0]
        self.assertEqual(
            (alpha["format"], alpha["episodes"], alpha["frames"], alpha["tasks"]),
            ("v2.1", 1, 3, ["pick up the block"]),
        )
        self.assertIsInstance(alpha["size_bytes"], int)
        self.assertEqual(datasets[1]["format"], "v3.0")
        self.assertEqual((datasets[1]["episodes"], datasets[1]["frames"]), (2, 10))

    def test_download_is_a_tar_gz_of_the_dataset_directory(self) -> None:
        status, headers, body = self.get("/datasets/alpha/download")
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "application/gzip")
        self.assertEqual(headers["content-disposition"], 'attachment; filename="alpha.tar.gz"')
        self.assertEqual(body[:2], b"\x1f\x8b")
        with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as archive:
            names = archive.getnames()
            self.assertTrue(all(name == "alpha" or name.startswith("alpha/") for name in names), names)
            self.assertIn("alpha/meta/info.json", names)
            member = archive.extractfile("alpha/meta/info.json")
            self.assertIsNotNone(member)
            self.assertEqual(json.loads(member.read())["codebase_version"], "v2.1")
            self.assertFalse(any("beta" in name for name in names))

    def test_download_streams_a_large_payload_intact(self) -> None:
        status, _, body = self.get("/datasets/beta/download")
        self.assertEqual(status, 200)
        with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as archive:
            member = archive.extractfile("beta/data/chunk-000/episode_000000.parquet")
            self.assertIsNotNone(member)
            payload = member.read()
        self.assertEqual(payload, b"p" * 200_000)


class TestDelete(DatasetServiceCase):
    def test_delete_removes_the_dataset_and_is_404_afterwards(self) -> None:
        status, headers, body = self.delete("/datasets/alpha")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"deleted": "alpha"})
        self.assertFalse((self.root / "alpha").exists())
        self.assertTrue((self.root / "beta").is_dir())
        status, headers, body = self.delete("/datasets/alpha")
        self.assertEqual(status, 404)
        self.assertEqual(headers["content-type"], "application/json")
        self.assertIn("error", json.loads(body))
        self.assertEqual(self.get("/datasets/alpha/download")[0], 404)
        listed = json.loads(self.get("/datasets")[2])["datasets"]
        self.assertEqual([item["name"] for item in listed], ["beta"])

    def test_missing_dataset_is_a_json_404(self) -> None:
        for method, path in (("GET", "/datasets/nope/download"), ("DELETE", "/datasets/nope")):
            with self.subTest(path=path):
                status, headers, body = _call(self.base + path, method)
                self.assertEqual(status, 404)
                self.assertEqual(headers["content-type"], "application/json")
                self.assertIn("error", json.loads(body))


class TestPathSafety(DatasetServiceCase):
    def test_bad_names_are_json_400_and_never_escape_the_root(self) -> None:
        outside = Path(self.tmp.name) / "outside"
        outside.mkdir()
        (outside / "marker.txt").write_text("keep", encoding="utf-8")
        bad = ("..%2Foutside", "bad%20name", "-lead", ".hidden")
        for name in bad:
            with self.subTest(name=name):
                status, headers, _ = self.get(f"/datasets/{name}/download")
                self.assertEqual(status, 400)
                self.assertEqual(headers["content-type"], "application/json")
                status, headers, _ = self.delete(f"/datasets/{name}")
                self.assertEqual(status, 400)
        self.assertTrue((outside / "marker.txt").is_file())
        self.assertEqual([item["name"] for item in json.loads(self.get("/datasets")[2])["datasets"]], ["alpha", "beta"])

    def test_a_symlink_pointing_outside_is_not_listed_downloaded_or_deleted(self) -> None:
        outside = write_dataset(Path(self.tmp.name), "outside")
        (self.root / "linked").symlink_to(outside)
        listed = json.loads(self.get("/datasets")[2])["datasets"]
        self.assertEqual([item["name"] for item in listed], ["alpha", "beta"])
        self.assertEqual(self.get("/datasets/linked/download")[0], 404)
        self.assertEqual(self.delete("/datasets/linked")[0], 404)
        self.assertTrue((outside / "meta" / "info.json").is_file())

    def test_unknown_routes_are_json_404(self) -> None:
        routes = (
            ("GET", "/"),
            ("GET", "/nope"),
            ("GET", "/datasets/alpha"),
            ("GET", "/datasets/alpha/download/extra"),
            ("DELETE", "/datasets"),
            ("DELETE", "/nope"),
        )
        for method, path in routes:
            with self.subTest(method=method, path=path):
                status, headers, body = _call(self.base + path, method)
                self.assertEqual(status, 404)
                self.assertEqual(headers["content-type"], "application/json")
                self.assertIn("error", json.loads(body))


class TestServiceLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "datasets"
        self.root.mkdir()

    def test_missing_root_lists_no_datasets(self) -> None:
        service = DatasetService(Path(self.tmp.name) / "absent", "127.0.0.1", 0)
        service.start()
        self.addCleanup(service.stop)
        status, _, body = _call(f"http://127.0.0.1:{service.port}/datasets")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"datasets": []})
        self.assertEqual(_call(f"http://127.0.0.1:{service.port}/datasets/x/download")[0], 404)

    def test_ephemeral_port_start_is_idempotent_and_stop_closes_the_socket(self) -> None:
        service = DatasetService(self.root, "127.0.0.1", 0)
        self.assertEqual(service.port, 0)
        service.start()
        bound = service.port
        self.assertGreater(bound, 0)
        service.start()
        self.assertEqual(service.port, bound)
        self.assertEqual(_call(f"http://127.0.0.1:{bound}/datasets")[0], 200)
        service.stop()
        service.stop()
        with socket.socket() as sock:
            sock.settimeout(0.5)
            self.assertNotEqual(sock.connect_ex(("127.0.0.1", bound)), 0)

    def test_an_unavailable_address_is_an_oserror(self) -> None:
        with socket.socket() as blocker:
            blocker.bind(("127.0.0.1", 0))
            blocker.listen(1)
            port = int(blocker.getsockname()[1])
            service = DatasetService(self.root, "127.0.0.1", port)
            with self.assertRaises(OSError):
                service.start()
            service.stop()
            self.assertEqual(service.port, port)


if __name__ == "__main__":
    unittest.main()
