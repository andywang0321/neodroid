"""DROID-style Cartesian teleop IK: one box-constrained least-squares tick.

Pure numpy. The solve minimises

    ||J dq - delta||^2 + REGULARIZATION_WEIGHT * ||dq||^2
        + NULLSPACE_GAIN * ||P (dq - dq_ref)||^2

over ``|dq_i| <= 0.2`` and ``q + dq`` inside the DROID joint limits with a
0.3 rad margin, where ``J`` is the 6x7 base-frame zero Jacobian at the flange
(``[linear; angular]``), ``P`` is the orthogonal projector onto ``null(J)``,
``dq_ref = NULLSPACE_GAIN * ([0]*7 - q)`` is DROID's nullspace bias per tick,
and the regularizer is 1e-2. With that regularizer the unconstrained
nullspace step is ``gain / (gain + regularizer)`` times the bias. The small
7-variable box QP is solved by an exact active-set loop; no scipy, no pinocchio.

Expected failure is a value: :class:`IkResult` carries ``dq=None`` and a
``failure`` code instead of raising.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import droid

CARTESIAN_DOF = 6
NULLSPACE_REFERENCE = np.zeros(droid.DOF, dtype=np.float64)
FAILURE_INVALID_INPUT = "invalid_input"
FAILURE_NO_FEASIBLE_DELTA = "no_feasible_delta"
FAILURE_NOT_CONVERGED = "not_converged"
_GRADIENT_TOLERANCE = 1e-9
_MAX_ITERATIONS = 100


@dataclass(frozen=True)
class IkResult:
    """Outcome of one teleop tick: the joint delta, or why there is none."""

    dq: np.ndarray | None = None
    failure: str | None = None

    @property
    def ok(self) -> bool:
        """True when ``dq`` is a usable joint delta."""
        return self.dq is not None


def solve_cartesian_delta(q: np.ndarray, jacobian: np.ndarray, delta: np.ndarray) -> IkResult:
    """Solve one tick's constrained QP for ``dq``; never raises for bad input."""
    inputs = _validated(q, jacobian, delta)
    if inputs is None:
        return IkResult(failure=FAILURE_INVALID_INPUT)
    q, J, delta = inputs
    bounds = joint_delta_bounds(q)
    if bounds is None:
        return IkResult(failure=FAILURE_NO_FEASIBLE_DELTA)
    lower, upper = bounds
    projector = _nullspace_projector(J)
    reference = droid.NULLSPACE_GAIN * (NULLSPACE_REFERENCE - q)
    H = J.T @ J + droid.REGULARIZATION_WEIGHT * np.eye(droid.DOF) + droid.NULLSPACE_GAIN * projector
    rhs = J.T @ delta + droid.NULLSPACE_GAIN * (projector @ reference)
    dq = _solve_box_qp(H, rhs, lower, upper)
    if dq is None:
        return IkResult(failure=FAILURE_NOT_CONVERGED)
    return IkResult(dq=dq)


def joint_delta_bounds(
    q: np.ndarray,
    limit: float = droid.ACTION_SCALE,
    margin: float = droid.JOINT_LIMIT_MARGIN_RAD,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Per-joint box for ``dq``; ``None`` when no delta keeps the margin."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (droid.DOF,) or not np.all(np.isfinite(q)):
        return None
    lower = np.maximum(-limit, droid.JOINT_LIMITS[:, 0] + margin - q)
    upper = np.minimum(limit, droid.JOINT_LIMITS[:, 1] - margin - q)
    if np.any(lower > upper):
        return None
    return lower, upper


def _validated(
    q: np.ndarray, jacobian: np.ndarray, delta: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Coerce the three inputs to float arrays; ``None`` on bad shape or NaN."""
    try:
        q_arr = np.asarray(q, dtype=np.float64)
        J = np.asarray(jacobian, dtype=np.float64)
        delta_arr = np.asarray(delta, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    shapes = (q_arr.shape == (droid.DOF,), J.shape == (CARTESIAN_DOF, droid.DOF), delta_arr.shape == (CARTESIAN_DOF,))
    if not all(shapes):
        return None
    if not (np.all(np.isfinite(q_arr)) and np.all(np.isfinite(J)) and np.all(np.isfinite(delta_arr))):
        return None
    return q_arr, J, delta_arr


def _nullspace_projector(jacobian: np.ndarray) -> np.ndarray:
    """Orthogonal projector onto ``null(J)`` from the SVD."""
    _, singular, vt = np.linalg.svd(jacobian, full_matrices=True)
    largest = float(singular[0]) if singular.size else 0.0
    tolerance = max(jacobian.shape) * np.finfo(np.float64).eps * largest
    rank = int(np.sum(singular > tolerance))
    basis = vt[rank:]
    return basis.T @ basis


def _solve_box_qp(H: np.ndarray, rhs: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray | None:
    """Minimise ``0.5 dq' H dq - rhs' dq`` over the box, by a primal active set.

    ``H`` must be symmetric positive definite (the regularizer guarantees it).
    Returns ``None`` when the loop did not converge within its iteration cap.
    """
    x = np.clip(np.zeros(len(rhs)), lower, upper)
    fixed = (upper - lower) <= 1e-12
    state = np.zeros(len(rhs), dtype=np.int8)  # 0 free, -1 at lower, +1 at upper
    state[fixed] = -1
    for _ in range(_MAX_ITERATIONS):
        target = _equality_target(H, rhs, x, state)
        direction = target - x
        alpha, blocker = _blocking_step(x, direction, lower, upper, state)
        if blocker is not None:
            x = x + alpha * direction
            above = bool(direction[blocker] > 0.0)
            x[blocker] = upper[blocker] if above else lower[blocker]
            state[blocker] = 1 if above else -1
            continue
        x = target
        drop = _violating_constraint(H @ x - rhs, state, fixed)
        if drop is None:
            return np.clip(x, lower, upper)
        state[drop] = 0
    return None


def _equality_target(H: np.ndarray, rhs: np.ndarray, x: np.ndarray, state: np.ndarray) -> np.ndarray:
    """The minimiser on the current face (active coordinates stay put)."""
    free = state == 0
    target = x.copy()
    if not np.any(free):
        return target
    H_ff = H[np.ix_(free, free)]
    residual = rhs[free] - H[np.ix_(free, ~free)] @ x[~free]
    try:
        solution = np.linalg.solve(H_ff, residual)
    except np.linalg.LinAlgError:
        solution = np.linalg.lstsq(H_ff, residual, rcond=None)[0]
    target[free] = solution
    return target


def _blocking_step(
    x: np.ndarray, direction: np.ndarray, lower: np.ndarray, upper: np.ndarray, state: np.ndarray
) -> tuple[float, int | None]:
    """Largest step in [0, 1] that stays in the box, and the first blocking index."""
    alpha, blocker = 1.0, None
    for index in range(len(x)):
        if state[index] != 0 or abs(direction[index]) <= 1e-12:
            continue
        room = (upper[index] - x[index]) if direction[index] > 0.0 else (x[index] - lower[index])
        step = room / abs(direction[index])
        if step < alpha - 1e-12:
            alpha, blocker = max(step, 0.0), index
    return alpha, blocker


def _violating_constraint(gradient: np.ndarray, state: np.ndarray, fixed: np.ndarray) -> int | None:
    """An active constraint whose gradient pushes into the box, or ``None`` if KKT holds."""
    drop, worst = None, _GRADIENT_TOLERANCE
    for index in range(len(gradient)):
        if fixed[index]:
            continue
        if state[index] == -1 and gradient[index] < -worst:
            drop, worst = index, -float(gradient[index])
        elif state[index] == 1 and gradient[index] > worst:
            drop, worst = index, float(gradient[index])
    return drop
