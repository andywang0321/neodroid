"""``FrankyArm.jacobian``: franky's base-frame zero Jacobian at ``Frame.Flange``.

The dev machine has no franky; a fake module stands in. What this pins: the
exact franky 2.1 call ``robot.model.zero_jacobian(Frame.Flange, q, Affine(), Affine())``,
the 6x7 row-major ``[linear; angular]`` result, defensive shape handling, and
fault mapping.
"""

from __future__ import annotations

import types
import unittest
from unittest.mock import MagicMock

import numpy as np
from artoo.droid import RESET_JOINTS
from artoo.hardware.contract import HardwareFault
from artoo.hardware.franky_arm import FrankyArm

from tests.test_franky_arm import _IP, _backend, _connect

Q = np.asarray(RESET_JOINTS, dtype=np.float64)


def jacobian_matrix() -> np.ndarray:
    return np.arange(42, dtype=np.float64).reshape(6, 7) / 10.0


def franky_fake(return_value: object = None, side_effect: BaseException | None = None) -> tuple[object, MagicMock]:
    """A ``FakeFranky`` exposing the ``Frame``/``Affine`` API the jacobian uses."""
    fake = _backend()
    fake.module.Frame = types.SimpleNamespace(Flange="Flange")
    fake.module.Affine = MagicMock(return_value="identity")
    model = fake.module.Robot.return_value.model
    model.zero_jacobian = MagicMock(
        return_value=jacobian_matrix() if return_value is None else return_value,
        side_effect=side_effect,
    )
    return fake, model.zero_jacobian


class TestJacobianCall(unittest.TestCase):
    def test_jacobian_calls_franky_model_zero_jacobian_at_the_flange(self) -> None:
        fake, zero_jacobian = franky_fake()
        arm = _connect(fake)
        result = arm.jacobian(Q)
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape, (6, 7))
        np.testing.assert_array_equal(result, jacobian_matrix())
        args = zero_jacobian.call_args.args
        self.assertEqual(args[0], "Flange")
        self.assertIsInstance(args[1], np.ndarray)
        np.testing.assert_array_equal(args[1], Q)
        self.assertEqual(args[2:], ("identity", "identity"))
        self.assertEqual(fake.module.Affine.call_count, 2)

    def test_jacobian_accepts_a_plain_sequence_for_q(self) -> None:
        fake, zero_jacobian = franky_fake()
        arm = _connect(fake)
        result = arm.jacobian(list(RESET_JOINTS))  # type: ignore[arg-type]
        np.testing.assert_array_equal(result, jacobian_matrix())
        np.testing.assert_array_equal(zero_jacobian.call_args.args[1], Q)

    def test_jacobian_before_connect_is_a_connection_fault(self) -> None:
        fault = FrankyArm(ip=_IP).jacobian(Q)
        self.assertIsInstance(fault, HardwareFault)
        self.assertEqual(fault.kind, "connection")

    def test_invalid_q_is_a_command_fault_before_franky(self) -> None:
        fake, zero_jacobian = franky_fake()
        arm = _connect(fake)
        for bad in (np.zeros(6), np.full(7, np.nan), np.zeros((7, 1))):
            fault = arm.jacobian(bad)
            self.assertIsInstance(fault, HardwareFault)
            self.assertEqual(fault.kind, "command")
        zero_jacobian.assert_not_called()


class TestJacobianShapes(unittest.TestCase):
    def test_a_7x6_matrix_is_transposed_back_to_6x7(self) -> None:
        expected = jacobian_matrix()
        fake, _zero = franky_fake(expected.T)
        np.testing.assert_array_equal(_connect(fake).jacobian(Q), expected)

    def test_a_flat_column_major_42_vector_is_reshaped(self) -> None:
        expected = jacobian_matrix()
        fake, _zero = franky_fake(expected.reshape(-1, order="F"))
        np.testing.assert_array_equal(_connect(fake).jacobian(Q), expected)

    def test_a_bad_shape_or_non_finite_jacobian_is_a_command_fault(self) -> None:
        bad_values = (np.zeros((6, 5)), np.zeros(41), np.full((6, 7), np.nan), np.full((6, 7), np.inf))
        for bad in bad_values:
            fake, _zero = franky_fake(bad)
            fault = _connect(fake).jacobian(Q)
            self.assertIsInstance(fault, HardwareFault)
            self.assertEqual(fault.kind, "command")


class TestJacobianFaults(unittest.TestCase):
    def test_franky_exceptions_map_to_fault_kinds(self) -> None:
        cases = (
            ("ControlException", "reflex"),
            ("NetworkException", "connection"),
            ("IncompatibleVersionException", "unsupported"),
        )
        for name, kind in cases:
            fake = _backend()
            fake.module.Frame = types.SimpleNamespace(Flange="Flange")
            fake.module.Affine = MagicMock(return_value="identity")
            fake.module.Robot.return_value.model.zero_jacobian = MagicMock(side_effect=fake.error(name))
            fault = _connect(fake).jacobian(Q)
            self.assertIsInstance(fault, HardwareFault)
            self.assertEqual(fault.kind, kind)
            self.assertIn(name, fault.message)

    def test_a_franky_without_the_jacobian_api_is_an_unsupported_fault(self) -> None:
        arm = _connect(_backend())
        fault = arm.jacobian(Q)
        self.assertIsInstance(fault, HardwareFault)
        self.assertEqual(fault.kind, "unsupported")


if __name__ == "__main__":
    unittest.main()
