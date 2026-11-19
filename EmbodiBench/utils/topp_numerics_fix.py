"""Numerically stable timing for degenerate two-point evaluation joint paths."""
import numpy as np

TINY_JOINT_DELTA = 1e-4
MIN_TINY_SAMPLES = 50  # The evaluation loop also interpolates grippers over these samples.


def analytic_two_point(path, time_step, velocity_limits, acceleration_limits):
    path = np.asarray(path, dtype=float)
    velocity = np.asarray(velocity_limits, dtype=float)
    acceleration = np.asarray(acceleration_limits, dtype=float)
    if (path.ndim != 2 or path.shape[0] != 2 or path.shape[1] == 0
            or velocity.shape != (path.shape[1],) or acceleration.shape != velocity.shape
            or not np.isfinite(path).all() or not np.isfinite(velocity).all()
            or not np.isfinite(acceleration).all() or (velocity <= 0).any()
            or (acceleration <= 0).any() or not np.isfinite(time_step) or time_step <= 0):
        raise ValueError("Invalid two-point path, time step, or joint limits")
    delta = path[1] - path[0]
    # Exact peak derivatives of 10s^3 - 15s^4 + 6s^5 on [0, 1].
    minimum_duration = max(float(np.max(1.875 * abs(delta) / velocity)),
                           float(np.sqrt(np.max((10 * np.sqrt(3) / 3) * abs(delta) / acceleration))))
    intervals = max(MIN_TINY_SAMPLES - 1, int(np.ceil(minimum_duration / time_step)))
    duration = intervals * time_step
    times = np.arange(intervals + 1, dtype=float) * time_step
    s = times / duration
    q = path[0] + (10*s**3 - 15*s**4 + 6*s**5)[:, None] * delta
    qd = ((30*s**2 - 60*s**3 + 30*s**4) / duration)[:, None] * delta
    qdd = ((60*s - 180*s**2 + 120*s**3) / duration**2)[:, None] * delta
    q[0], q[-1] = path[0], path[1]
    qd[0] = qd[-1] = 0
    qdd[0] = qdd[-1] = 0
    return times, q, qd, qdd, duration


def stable_topp(planner, path, time_step, verbose=False):
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or not np.isfinite(path).all():
        raise ValueError("TOPP path must be a finite 2D array")
    tiny = path.shape[0] == 2 and path.shape[1] > 0 and np.max(abs(path[1] - path[0])) <= TINY_JOINT_DELTA
    if tiny:
        return analytic_two_point(path, time_step, planner.joint_vel_limits, planner.joint_acc_limits), "analytic_tiny_two_point"
    try:
        result = planner.TOPP(path, time_step, verbose=verbose)
    except RuntimeError as error:
        # Real captured stack targets reproduce this TOPPRA numerical failure
        # even at milliradian scale. For a straight two-point joint path an
        # exact bounded time law exists; preserve the target instead of holding.
        if str(error) != "Fail to parameterize path" or path.shape[0] != 2:
            raise
        return analytic_two_point(path, time_step, planner.joint_vel_limits, planner.joint_acc_limits), "analytic_recovered_two_point"
    if path.shape[0] == 2 and len(result[0]) == 0:
        return analytic_two_point(path, time_step, planner.joint_vel_limits, planner.joint_acc_limits), "analytic_empty_two_point"
    return result, "mplib_topp"
