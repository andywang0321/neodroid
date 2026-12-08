"""The validated ``[lifecycle]`` configuration section."""

from __future__ import annotations

from dataclasses import dataclass

from . import droid
from .config_toml import is_positive_finite, read_section


@dataclass(frozen=True)
class LifecycleConfig:
    """``[lifecycle]``: warm-up, idle grace, and park pose for the always-on station."""

    warm_on_boot: bool = True
    idle_grace_s: float = 300.0
    connect_timeout_s: float = 60.0
    park_joints: tuple[float, ...] | None = None


def parse_lifecycle(raw: object, problems: list[str]) -> LifecycleConfig:
    return read_section(LifecycleConfig, raw, "lifecycle", problems)


def lifecycle_problems(lifecycle: object) -> list[str]:
    if not isinstance(lifecycle, LifecycleConfig):
        return ["lifecycle must be a [lifecycle] table"]
    problems: list[str] = []
    if not isinstance(lifecycle.warm_on_boot, bool):
        problems.append("lifecycle.warm_on_boot must be a boolean")
    for name in ("idle_grace_s", "connect_timeout_s"):
        if not is_positive_finite(getattr(lifecycle, name)):
            problems.append(f"lifecycle.{name} must be finite and positive")
    if lifecycle.park_joints is not None:
        problems += [
            "lifecycle." + problem.replace("reset_joints", "park_joints")
            for problem in droid.reset_joints_problems(lifecycle.park_joints)
        ]
    return problems
