def planner_process_worker(conn, args):
    planner = None
    phase = "initialization"
    replay_data = bool(args.get("replay_data", False))
    try:
        # Include import/CUDA initialization failures in the startup handshake.
        from .planner import CuroboPlanner
        planner = CuroboPlanner(
            args["origin_pose"], args["joints_name"], args["all_joints"],
            yml_path=args["yml_path"], replay_data=replay_data,
        )
        conn.send({"status": "READY"})
        while True:
            msg = conn.recv()
            phase = msg["cmd"]
            if phase == "update_origin_pose":
                planner.robot_origion_pose = msg["robot_origin_pose"]
                conn.send("ok")
            elif phase == "reset":
                if "robot_origin_pose" in msg:
                    planner.robot_origion_pose = msg["robot_origin_pose"]
                # Replay has neither MotionGen; planning uses BOTH engines.
                if not replay_data:
                    planner.motion_gen.reset(reset_seed=True)
                    planner.motion_gen_batch.reset(reset_seed=True)
                conn.send("ok")
            elif phase in ("plan_path", "plan_batch"):
                if replay_data:
                    raise RuntimeError("Motion planning requested from a replay planner")
                if phase == "plan_path":
                    result = planner.plan_path(
                        msg["qpos"], msg["target_pose"],
                        constraint_pose=msg.get("constraint_pose"), arms_tag=msg["arms_tag"],
                    )
                else:
                    result = planner.plan_batch(
                        msg["qpos"], msg["target_pose_list"],
                        constraint_pose=msg.get("constraint_pose"), arms_tag=msg["arms_tag"],
                    )
                conn.send(result)
            elif phase == "plan_grippers":
                conn.send(planner.plan_grippers(msg["now_val"], msg["target_val"]))
            elif phase == "update_point_cloud":
                planner.update_point_cloud(msg["pcd"], resolution=msg.get("resolution", 0.02))
                conn.send("ok")
            elif phase == "exit":
                planner = None
                conn.send({"status": "EXITED"})
                break
            else:
                raise ValueError(f"Unknown command {phase}")
    except (EOFError, BrokenPipeError):
        pass
    except Exception as error:
        try:
            conn.send({"error": f"{type(error).__name__}: {error}", "phase": phase})
        except (EOFError, OSError):
            pass
    finally:
        planner = None
        conn.close()
