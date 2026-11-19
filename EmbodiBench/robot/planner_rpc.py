"""Bounded planner IPC: child/GPU failures must never leave a collector waiting forever."""
import os
import time
import threading
class PlannerProcessError(RuntimeError):
    pass

def send_planner(conn, proc, message, timeout=None):
    """Bound a potentially blocked pipe write as well as the reply wait."""
    timeout = float(os.environ.get("EMBODIBENCH_PLANNER_TIMEOUT", "120")) if timeout is None else timeout
    if getattr(conn, "_planner_faulted", False):
        raise PlannerProcessError("Planner connection is faulted; refusing another request")
    if not proc.is_alive():
        raise PlannerProcessError(f"Planner child exited before send; pid={proc.pid} exitcode={proc.exitcode}")
    done, errors = threading.Event(), []
    def send():
        try:
            conn.send(message)
        except Exception as error:
            errors.append(error)
        finally:
            done.set()
    threading.Thread(target=send, daemon=True).start()
    if not done.wait(timeout):
        conn._planner_faulted = True
        raise PlannerProcessError(f"Planner send timed out after {timeout}s; pid={proc.pid}")
    if errors:
        raise PlannerProcessError(f"Planner send failed; pid={proc.pid}: {errors[0]}") from errors[0]

def recv_planner(conn, proc, timeout=None):
    """Deadline covers the entire message, including a partially written frame."""
    timeout = float(os.environ.get("EMBODIBENCH_PLANNER_TIMEOUT", "120")) if timeout is None else timeout
    if getattr(conn, "_planner_faulted", False):
        raise PlannerProcessError("Planner connection is faulted; refusing another receive")
    deadline = time.monotonic() + timeout
    done, results, errors = threading.Event(), [], []
    def receive():
        try:
            # poll() alone only promises the header or some bytes, not a whole
            # numpy trajectory. A child can stall after sending a partial frame.
            results.append(conn.recv())
        except Exception as error:
            errors.append(error)
        finally:
            done.set()
    threading.Thread(target=receive, daemon=True).start()
    while True:
        if done.wait(min(.2, max(0, deadline-time.monotonic()))):
            if errors:
                conn._planner_faulted = True
                raise PlannerProcessError(f"Planner connection closed; child pid={proc.pid} exitcode={proc.exitcode}: {errors[0]}") from errors[0]
            result = results[0]
            if isinstance(result, dict) and "error" in result:
                raise PlannerProcessError("Planner child error: " + str(result["error"]))
            return result
        if not proc.is_alive():
            conn._planner_faulted = True
            proc.join(timeout=0)
            raise PlannerProcessError(f"Planner child exited; pid={proc.pid} exitcode={proc.exitcode}")
        if time.monotonic() >= deadline:
            conn._planner_faulted = True
            raise PlannerProcessError("Planner reply timed out after %ss; pid=%s" % (timeout,proc.pid))
