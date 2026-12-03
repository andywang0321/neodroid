"""Binary image frame codec tests (contract §2, §10, §11)."""

from __future__ import annotations

import struct
import unittest

from neodroid_protocol.codec import decode_frame, encode_frame
from neodroid_protocol.types import (
    ENCODING_RGB8,
    FRAME_HEADER_BYTES,
    FRAME_MAGIC,
    FRAME_VERSION,
    FrameHeader,
)

KEY = "observation/wrist_image_left"
WIDTH = 320
HEIGHT = 180
PAYLOAD = bytes(range(256)) * (WIDTH * HEIGHT * 3 // 256)


def _header(**overrides: object) -> FrameHeader:
    values: dict[str, object] = {
        "key": KEY,
        "obs_seq": 7,
        "t_capture_ns": 123456789,
        "width": WIDTH,
        "height": HEIGHT,
        "encoding": ENCODING_RGB8,
    }
    values.update(overrides)
    return FrameHeader(**values)


def _raw_frame(key_bytes: bytes, key_len: int, width: int = 1, height: int = 1) -> bytes:
    prefix = struct.pack("<BBBB", FRAME_MAGIC, FRAME_VERSION, ENCODING_RGB8, key_len)
    trailer = struct.pack("<QQHH", 0, 0, width, height)
    return prefix + key_bytes + trailer + b"\x00" * (width * height * 3)


def _mutated(frame: bytes, offset: int, value: int) -> bytes:
    data = bytearray(frame)
    data[offset] = value
    return bytes(data)


class TestFrameRoundTrip(unittest.TestCase):
    def test_large_320x180_frame_round_trips(self) -> None:
        frame = encode_frame(_header(), PAYLOAD)
        self.assertEqual(len(frame), FRAME_HEADER_BYTES + len(KEY.encode("utf-8")) + len(PAYLOAD))
        header, payload = decode_frame(frame)
        self.assertEqual(header, _header())
        self.assertEqual(payload, PAYLOAD)

    def test_minimal_frame_round_trips(self) -> None:
        header = _header(key="a", obs_seq=0, t_capture_ns=0, width=1, height=1)
        encoded = encode_frame(header, b"\x01\x02\x03")
        self.assertEqual(len(encoded), FRAME_HEADER_BYTES + 1 + 3)
        self.assertEqual(decode_frame(encoded), (header, b"\x01\x02\x03"))

    def test_utf8_key_round_trips(self) -> None:
        key = "observación/图像"
        header = _header(key=key, width=2, height=1)
        encoded = encode_frame(header, b"\x00" * 6)
        decoded_header, _ = decode_frame(encoded)
        self.assertEqual(decoded_header.key, key)

    def test_u64_fields_round_trip_at_maximum(self) -> None:
        header = _header(obs_seq=2**64 - 1, t_capture_ns=2**64 - 1, width=1, height=1)
        decoded_header, _ = decode_frame(encode_frame(header, b"\x00\x00\x00"))
        self.assertEqual(decoded_header.obs_seq, 2**64 - 1)
        self.assertEqual(decoded_header.t_capture_ns, 2**64 - 1)

    def test_maximum_key_length_round_trips(self) -> None:
        key = "k" * 255
        header = _header(key=key, width=1, height=1)
        decoded_header, _ = decode_frame(encode_frame(header, b"\x00\x00\x00"))
        self.assertEqual(decoded_header.key, key)


class TestFrameRejectsBadHeader(unittest.TestCase):
    def test_bad_magic_rejected(self) -> None:
        frame = encode_frame(_header(), PAYLOAD)
        with self.assertRaises(ValueError):
            decode_frame(_mutated(frame, 0, 0x00))

    def test_bad_version_rejected(self) -> None:
        frame = encode_frame(_header(), PAYLOAD)
        with self.assertRaises(ValueError):
            decode_frame(_mutated(frame, 1, FRAME_VERSION + 1))

    def test_unsupported_encoding_rejected_on_decode(self) -> None:
        frame = encode_frame(_header(), PAYLOAD)
        with self.assertRaises(ValueError):
            decode_frame(_mutated(frame, 2, 1))

    def test_unsupported_encoding_rejected_on_encode(self) -> None:
        with self.assertRaises(ValueError):
            encode_frame(_header(encoding=1), PAYLOAD)

    def test_truncated_prefix_rejected(self) -> None:
        for data in (b"", b"\x4e", b"\x4e\x01", b"\x4e\x01\x00"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                decode_frame(data)

    def test_truncated_key_or_trailer_rejected(self) -> None:
        for data in (b"\x4e\x01\x00\x05abc", _raw_frame(b"abc", 5)[:20]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                decode_frame(data)

    def test_zero_key_length_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decode_frame(_raw_frame(b"", 0))

    def test_invalid_utf8_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decode_frame(_raw_frame(b"\xff", 1))


class TestFrameRejectsBadKey(unittest.TestCase):
    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            encode_frame(_header(key=""), PAYLOAD)

    def test_key_longer_than_255_bytes_rejected(self) -> None:
        with self.assertRaises(ValueError):
            encode_frame(_header(key="k" * 256), PAYLOAD)

    def test_multibyte_key_length_is_counted_in_bytes(self) -> None:
        with self.assertRaises(ValueError):
            encode_frame(_header(key="é" * 128), PAYLOAD)

    def test_lone_surrogate_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            encode_frame(_header(key="\ud800"), PAYLOAD)


class TestFrameRejectsBadPayload(unittest.TestCase):
    def test_payload_size_mismatch_rejected_on_encode(self) -> None:
        with self.assertRaises(ValueError):
            encode_frame(_header(width=2, height=1), b"\x00\x00\x00")

    def test_payload_size_mismatch_rejected_on_decode(self) -> None:
        frame = encode_frame(_header(), PAYLOAD)
        for data in (frame[:-1], frame + b"\x00"):
            with self.subTest(size=len(data)), self.assertRaises(ValueError):
                decode_frame(data)

    def test_non_positive_dimensions_rejected(self) -> None:
        for width, height in ((0, 1), (1, 0), (-1, 1), (1, -1)):
            with self.subTest(width=width, height=height), self.assertRaises(ValueError):
                encode_frame(_header(width=width, height=height), b"\x00")

    def test_dimensions_above_u16_rejected(self) -> None:
        with self.assertRaises(ValueError):
            encode_frame(_header(width=65536, height=1), b"\x00")

    def test_out_of_range_u64_fields_rejected(self) -> None:
        for overrides in ({"obs_seq": -1}, {"obs_seq": 2**64}, {"t_capture_ns": -5}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                encode_frame(_header(**overrides), PAYLOAD)


if __name__ == "__main__":
    unittest.main()
