"""Hardware boundaries for the real station.

The station imports the frozen interfaces from here; concrete backends live in
sibling modules (``fake_arm``, ``franky_arm``, ``null_gripper``,
``robotiq_gripper``) and the ZED cameras under ``artoo.cameras``.  Hardware SDKs
are imported only inside those backend modules.
"""

from .contract import (
    ArmPort,
    ArmState,
    CameraFrame,
    CameraPort,
    CollisionThresholds,
    GripperPort,
    HardwareFault,
    ImpedanceGains,
    Payload,
)

__all__ = [
    "ArmPort",
    "ArmState",
    "CameraFrame",
    "CameraPort",
    "CollisionThresholds",
    "GripperPort",
    "HardwareFault",
    "ImpedanceGains",
    "Payload",
]
