"""One active embodiment's planners, with explicit startup and shutdown barriers.

This module deliberately has no simulator, torch or cuRobo imports so lifecycle
failure handling can be tested without initializing a GPU.
"""
import hashlib
import json
import os
from pathlib import Path

from .planner_rpc import PlannerProcessError, recv_planner, send_planner


def planner_identity(args):
    identity = {k: args[k] for k in ("joints_name", "all_joints", "replay_data") if k in args}
    identity["replay_data"] = bool(args.get("replay_data", False))
    for name in ("yml_path", "urdf_path"):
        if name in args:
            path = Path(args[name]).expanduser().resolve()
            identity[name] = [str(path), hashlib.sha256(path.read_bytes()).hexdigest()]
    return json.dumps(identity, sort_keys=True)


class PlannerPool:
    def __init__(self, context, worker, startup_timeout=None, shutdown_timeout=None):
        self.context = context
        self.worker = worker
        self.startup_timeout = float(os.environ.get("EMBODIBENCH_PLANNER_START_TIMEOUT", "300")) if startup_timeout is None else startup_timeout
        self.shutdown_timeout = float(os.environ.get("EMBODIBENCH_PLANNER_STOP_TIMEOUT", "5")) if shutdown_timeout is None else shutdown_timeout
        self.endpoints = {}
        self.identities = {}
        self.failed = False

    def ensure(self, specs):
        if self.failed:
            raise PlannerProcessError("Planner pool is faulted; stop this collector instead of spawning replacements")
        try:
            identities = {side: planner_identity(args) for side, args in specs.items()}
            if identities != self.identities:
                # No new CUDA process may start until BOTH old arms have exited.
                self.close()
                for side, args in specs.items():
                    conn, child_conn = self.context.Pipe()
                    proc = self.context.Process(target=self.worker, args=(child_conn, args))
                    proc.daemon = True
                    try:
                        proc.start()
                    except BaseException:
                        conn.close()
                        raise
                    finally:
                        child_conn.close()
                    self.endpoints[side] = {"conn": conn, "proc": proc}
                    ready = recv_planner(conn, proc, timeout=self.startup_timeout)
                    if ready != {"status": "READY"}:
                        raise PlannerProcessError(f"Invalid planner startup response: {ready!r}")
                    print(f"[planner] ready arm={side} pid={proc.pid} replay={bool(args.get('replay_data'))}", flush=True)
                self.identities = identities
            for side, args in specs.items():
                endpoint = self.endpoints[side]
                send_planner(endpoint["conn"], endpoint["proc"], {
                    "cmd": "reset", "robot_origin_pose": args["origin_pose"],
                })
                if recv_planner(endpoint["conn"], endpoint["proc"]) != "ok":
                    raise PlannerProcessError(f"Invalid reset response from {side} planner")
            return self.endpoints
        except BaseException as error:
            self.failed = True
            try:
                self.close()
            except PlannerProcessError as cleanup_error:
                raise PlannerProcessError(f"{error}; cleanup also failed: {cleanup_error}") from error
            if isinstance(error, (PlannerProcessError, KeyboardInterrupt, SystemExit)):
                raise
            raise PlannerProcessError(f"Planner lifecycle failed: {error}") from error

    def close(self):
        errors = []
        for side, endpoint in list(self.endpoints.items()):
            conn, proc = endpoint["conn"], endpoint["proc"]
            problem = None
            try:
                if proc.is_alive():
                    send_planner(conn, proc, {"cmd": "exit"}, timeout=self.shutdown_timeout)
                    if recv_planner(conn, proc, timeout=self.shutdown_timeout) != {"status": "EXITED"}:
                        problem = "missing exit acknowledgement"
                proc.join(timeout=self.shutdown_timeout)
            except (PlannerProcessError, OSError) as error:
                problem = str(error)
            # A failed shutdown is terminal even if SIGTERM/SIGKILL succeeds.
            # Never silently resume creating CUDA contexts on that worker.
            try:
                if proc.is_alive():
                    problem = problem or "planner did not exit after acknowledgement"
                    proc.terminate()
                    proc.join(timeout=self.shutdown_timeout)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=self.shutdown_timeout)
            except OSError as error:
                problem = f"{problem or 'shutdown'}; signal failed: {error}"
            if proc.is_alive():
                problem = f"{problem}; pid={proc.pid} still alive after SIGKILL"
            else:
                if proc.exitcode != 0:
                    problem = problem or f"planner exited with code {proc.exitcode}"
                print(f"[planner] reaped arm={side} pid={proc.pid} exitcode={proc.exitcode}", flush=True)
                self.endpoints.pop(side)
            conn.close()
            if problem:
                errors.append(f"{side}: {problem}")
        self.identities = {}
        if errors:
            self.failed = True
            raise PlannerProcessError("Planner shutdown failed; do not reuse this GPU worker: " + "; ".join(errors))
