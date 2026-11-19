"""Physical Lift success criterion shared by data collection and evaluation."""
import functools
from collections import deque
import hashlib
import math
import json
from pathlib import Path
import xml.etree.ElementTree as ET

MODE = "eitherarm_height_grasp_hold15_lift_v26"
COLLECTION_MODE = "simultaneous_grasp_hold15_collection"
ARM_POLICY = "any_complete_arm"
ALL_ARM_POLICY = "all_required_arms"
HEIGHT_THRESHOLD = 0.90
MIN_RISE = 0.03
GRIPPER_HOLD_TOLERANCE = 0.02
MIN_NORMAL_FORCE = 0.5
SURFACE_TOLERANCE = 0.002
HOLD_STEPS = 15
HOLD_CONDITION = "height_and_grasp"
CLOSING_COS = 0.5
PAIR_COS = 0.5
MIN_PAIR_SPAN = 0.001
IMPULSE_EPS = 1e-10


LIFT_TASKS = ("lift_single", "lift_dual_ss", "lift_dual_os")


def required_arms(task_name):
    """Grippers present in this task layout."""
    if task_name == "lift_single":
        return ["left"]
    if task_name in ("lift_dual_ss", "lift_dual_os"):
        return ["left", "right"]
    raise ValueError("Unsupported lift task: " + str(task_name))


def grasp_satisfied(frame):
    if frame["arm_policy"] == ALL_ARM_POLICY:
        return frame["qualifying_arms"] == frame["required_arms"]
    if frame["arm_policy"] == ARM_POLICY:
        return bool(frame["qualifying_arms"])
    raise ValueError(f"Unknown Lift arm policy: {frame['arm_policy']}")


def finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Non-finite lift physical measurement")
    return value


def vector(value):
    if len(value) != 3:
        raise ValueError("Expected three-vector")
    return [finite(x) for x in value]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def unit(value):
    value = vector(value)
    length = math.sqrt(dot(value, value))
    if length < 1e-12:
        raise ValueError("Degenerate physical direction")
    return [x / length for x in value]


def pair_evidence(fingers):
    """Opposing bearing patches must pinch along their connecting line."""
    if not all(f["force_ok"] for f in fingers):
        return dict(ok=False, reason="missing_verified_finger_force")
    a, b = fingers
    delta = [y - x for x, y in zip(a["contact_centroid"], b["contact_centroid"])]
    span = math.sqrt(dot(delta, delta))
    if span < MIN_PAIR_SPAN:
        return dict(ok=False, reason="coincident_patches", span=span)
    direction = [x / span for x in delta]
    reverse = [-x for x in direction]
    scores = dict(span=span,
                  normal_line_cos0=dot(a["contact_normal"], direction),
                  normal_line_cos1=dot(b["contact_normal"], reverse),
                  closing_line_cos0=dot(a["closing_direction"], direction),
                  closing_line_cos1=dot(b["closing_direction"], reverse),
                  normal_opposition=-dot(a["contact_normal"], b["contact_normal"]),
                  closing_opposition=-dot(a["closing_direction"], b["closing_direction"]))
    ok = (all(scores[key] >= PAIR_COS for key in
              ("normal_line_cos0", "normal_line_cos1", "closing_line_cos0",
               "closing_line_cos1", "normal_opposition"))
          and scores["closing_opposition"] >= .95)
    return dict(ok=ok, reason="opposing_pinch" if ok else "not_opposing_pinch", **scores)


def closure_evidence(robot, side, tolerance):
    articulation = getattr(robot, side + "_entity")
    active = list(articulation.get_active_joints())
    qpos = articulation.get_qpos()
    closed_end, open_end = map(finite, getattr(robot, side + "_gripper_scale"))
    span = open_end - closed_end
    if span == 0:
        raise ValueError("Degenerate gripper range")
    command = finite(getattr(robot, "get_" + side + "_gripper_val")())
    joints = []
    for joint, multiplier, offset in getattr(robot, side + "_gripper"):
        multiplier, offset = finite(multiplier), finite(offset)
        if multiplier == 0:
            continue
        actual = finite(qpos[active.index(joint)])
        target = finite(joint.get_drive_target()[0])
        measured = ((actual - offset) / multiplier - closed_end) / span
        desired = ((target - offset) / multiplier - closed_end) / span
        holding = (command < 1 - tolerance and desired < 1 - tolerance
                   and command <= measured + tolerance and desired <= measured + tolerance)
        joints.append(dict(name=joint.get_name(), measured=measured, target=desired,
                           command=command, holding=holding))
    if not joints:
        raise ValueError("Missing movable gripper joint")
    return dict(command=command, tolerance=tolerance, joints=joints,
                closed=all(j["holding"] for j in joints))


def _origin_matrix(element):
    import numpy as np
    result = np.eye(4)
    if element is None:
        return result
    xyz = [float(x) for x in element.get("xyz", "0 0 0").split()]
    roll, pitch, yaw = [float(x) for x in element.get("rpy", "0 0 0").split()]
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
                             math.sin(pitch), math.cos(yaw), math.sin(yaw))
    result[:3, :3] = [[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                      [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]]
    result[:3, 3] = vector(xyz)
    return result


@functools.lru_cache(maxsize=512)
def _finger_geometry(urdf_path, joint_name, multiplier, gripper_span):
    import numpy as np
    import trimesh
    path = Path(urdf_path).resolve()
    source = path.read_bytes()
    root = ET.fromstring(source)
    joints = {j.get("name"): j for j in root.findall("joint")}
    joint = joints[joint_name]
    if joint.get("type") != "prismatic" or multiplier * gripper_span == 0:
        raise ValueError("Unsupported gripper kinematics: " + joint_name)
    axis = np.array(unit([float(x) for x in joint.find("axis").get("xyz").split()]))
    # URDF prismatic child orientation equals the joint frame orientation.
    closing_local = -axis * (1 if multiplier * gripper_span > 0 else -1)
    child = joint.find("child").get("link")
    link = next(l for l in root.findall("link") if l.get("name") == child)
    meshes, records = [], []
    for collision in link.findall("collision"):
        geometry = collision.find("geometry")
        mesh_element = geometry.find("mesh")
        if mesh_element is not None:
            filename = mesh_element.get("filename")
            if filename.startswith("package://"):
                raise ValueError("Unresolved package URI: " + filename)
            mesh_path = (path.parent / filename).resolve()
            mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
            if not isinstance(mesh, trimesh.Trimesh):
                raise ValueError("Expected triangle collision mesh: " + str(mesh_path))
            mesh = mesh.copy()
            mesh.apply_scale([float(x) for x in mesh_element.get("scale", "1 1 1").split()])
            records.append(dict(path=str(mesh_path), sha256=hashlib.sha256(mesh_path.read_bytes()).hexdigest()))
        elif geometry.find("box") is not None:
            mesh = trimesh.creation.box(extents=[float(x) for x in geometry.find("box").get("size").split()])
            records.append(dict(primitive="box"))
        else:
            raise ValueError("Unsupported original finger collision geometry")
        mesh.apply_transform(_origin_matrix(collision.find("origin")))
        if not mesh.is_winding_consistent:
            raise ValueError("Inconsistent original finger mesh winding")
        meshes.append(mesh)
    if not meshes:
        raise ValueError("Finger has no original collision surface")
    mesh = trimesh.util.concatenate(meshes)
    inner = np.asarray(mesh.face_normals) @ closing_local >= CLOSING_COS
    if not np.any(inner):
        raise ValueError("No inward-facing original finger surfaces")
    pad = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces[inner], process=False)
    return dict(mesh=pad, closing_local=closing_local,
                metadata=dict(urdf_path=str(path), urdf_sha256=hashlib.sha256(source).hexdigest(),
                              joint=joint_name, child_link=child, source_meshes=records,
                              original_triangles=int(len(mesh.faces)), pad_triangles=int(len(pad.faces))))


def capture_initial(task):
    """Call after settling and before any policy/expert movement. No scene step."""
    sides = required_arms(task.task_name)
    if bool(task.is_dual_arm) != (len(sides) == 2):
        raise ValueError("Lift task name and arm count disagree")
    specs = {}
    for side in sides:
        robot = task.robot
        if getattr(robot, side + "_fix_gripper_name"):
            raise ValueError("Lift requires two movable gripper fingers")
        closed, opened = map(finite, getattr(robot, side + "_gripper_scale"))
        arm_specs = []
        for joint, multiplier, _ in getattr(robot, side + "_gripper"):
            geometry = _finger_geometry(str(getattr(robot, side + "_urdf_path")), joint.get_name(),
                                        finite(multiplier), opened - closed)
            arm_specs.append(dict(entity=joint.child_link.entity, link=joint.child_link, geometry=geometry))
        if len(arm_specs) != 2 or len({s["entity"] for s in arm_specs}) != 2:
            raise ValueError("Expected two distinct configured fingers")
        specs[side] = arm_specs
    if len({s["entity"] for arm in specs.values() for s in arm}) != 2 * len(sides):
        raise ValueError("Arms must use distinct entities")
    task._lift_finger_specs = specs
    task._lift_initial_height = finite(task.block.get_pose().p[2])
    task._lift_initial_pose = dict(p=vector(task.block.get_pose().p), q=[finite(x) for x in task.block.get_pose().q])
    return dict(initial_height=task._lift_initial_height, initial_pose=task._lift_initial_pose,
                geometry={side: [s["geometry"]["metadata"] for s in arm] for side, arm in specs.items()})


def _surface_records(spec, records, tolerance):
    import numpy as np
    import trimesh
    matrix = spec["link"].get_pose().to_transformation_matrix()
    rotation, translation = matrix[:3, :3], matrix[:3, 3]
    selected = [r for r in records if r["normal_impulse"] > IMPULSE_EPS and r["closing_cos"] >= CLOSING_COS]
    if not selected:
        return
    local = (np.asarray([r["position"] for r in selected]) - translation) @ rotation
    closest, distances, triangles = trimesh.proximity.closest_point_naive(spec["geometry"]["mesh"], local)
    for r, p, cp, distance, tri in zip(selected, local, closest, distances, triangles):
        surface_normal = rotation @ spec["geometry"]["mesh"].face_normals[int(tri)]
        alignment = dot(r["object_normal"], vector(surface_normal))
        r.update(surface_distance=finite(distance), surface_normal_alignment=finite(alignment),
                 finger_local_position=vector(p), original_surface_point=vector(rotation @ cp + translation),
                 original_surface_normal=vector(surface_normal), original_triangle=int(tri),
                 surface_ok=bool(distance <= tolerance and alignment >= CLOSING_COS))
        r["accepted"] = r["surface_ok"]


def measure(task):
    """Measure the block and both fingers of each eligible arm after one physics step."""
    if not hasattr(task, "_lift_finger_specs") or task._lift_initial_height is None:
        raise ValueError("capture_initial must run after settling and before movement")
    sides = required_arms(task.task_name)
    dt = finite(task.scene.get_timestep())
    if dt <= 0:
        raise ValueError("Invalid physics timestep")
    target = task.block.actor
    specs = task._lift_finger_specs
    mapping = {spec["entity"]: (side, i) for side in sides for i, spec in enumerate(specs[side])}
    arms = {}
    for side in sides:
        arm = closure_evidence(task.robot, side, GRIPPER_HOLD_TOLERANCE)
        arm["fingers"] = []
        for spec in specs[side]:
            matrix = spec["link"].get_pose().to_transformation_matrix()
            direction = unit(matrix[:3, :3] @ spec["geometry"]["closing_local"])
            arm["fingers"].append(dict(name=spec["entity"].name, entity_id=str(id(spec["entity"])),
                                       closing_direction=direction, geometry=spec["geometry"]["metadata"],
                                       contacts=[], raw_normal_force=0.0, valid_normal_force=0.0,
                                       geometric_point_count=0, min_separation=None, force_ok=False,
                                       contact_centroid=None, contact_normal=None))
        arms[side] = arm
    supports = []
    for contact in task.scene.get_contacts():
        entities = [body.entity for body in contact.bodies]
        if target not in entities:
            continue
        target_index = entities.index(target)
        other = entities[1-target_index]
        sign = 1 if target_index == 0 else -1
        for point in contact.points:
            separation = finite(point.separation)
            normal = unit(point.normal)
            impulse = vector(point.impulse)
            normal_impulse = max(dot(impulse, normal), 0.0)
            normal_force = normal_impulse / dt
            if other not in mapping:
                if separation <= 0 or normal_impulse > IMPULSE_EPS:
                    supports.append(dict(name=other.name, entity_id=str(id(other)), separation=separation,
                                         normal_force=normal_force, position=vector(point.position)))
                continue
            side, index = mapping[other]
            finger = arms[side]["fingers"][index]
            object_normal = [sign*x for x in normal]
            record = dict(position=vector(point.position), separation=separation,
                          contact_body_order=[e.name for e in entities], target_body_index=target_index,
                          object_normal=object_normal, object_impulse=[sign*x for x in impulse],
                          normal_impulse=normal_impulse, normal_force=normal_force,
                          closing_cos=dot(object_normal, finger["closing_direction"]),
                          surface_distance=None, surface_normal_alignment=None,
                          surface_ok=False, accepted=False)
            finger["contacts"].append(record)
            finger["raw_normal_force"] += normal_force
            finger["geometric_point_count"] += 1
            old = finger["min_separation"]
            finger["min_separation"] = separation if old is None else min(old, separation)
    height = finite(task.block.get_pose().p[2])
    rise = height - task._lift_initial_height
    height_ok = height > HEIGHT_THRESHOLD
    rise_ok = rise + 1e-9 >= MIN_RISE
    # Geometry is needed when any one complete arm can qualify this step.
    # Existing support contact does not skip this check or disqualify a grasp.
    # Finger/closure conditions must still belong to that same arm.
    geometry_checked = height_ok and rise_ok and any(
        arm["closed"] and all(f["raw_normal_force"] >= MIN_NORMAL_FORCE for f in arm["fingers"])
        for arm in arms.values())
    for side, arm in arms.items():
        for spec, finger in zip(specs[side], arm["fingers"]):
            if geometry_checked:
                _surface_records(spec, finger["contacts"], SURFACE_TOLERANCE)
            good = [r for r in finger["contacts"] if r["accepted"]]
            total_force = sum(r["normal_force"] for r in good)
            finger["valid_normal_force"] = total_force
            finger["force_ok"] = total_force >= MIN_NORMAL_FORCE
            if total_force > 0:
                finger["contact_centroid"] = [sum(r["normal_force"]*r["position"][k] for r in good)/total_force for k in range(3)]
                finger["contact_normal"] = unit([sum(r["normal_force"]*r["object_normal"][k] for r in good) for k in range(3)])
        arm["contact_ok"] = all(f["force_ok"] for f in arm["fingers"])
        arm["pinch"] = pair_evidence(arm["fingers"])
        arm["grasp_ok"] = arm["closed"] and arm["contact_ok"] and arm["pinch"]["ok"]
    return dict(contact_mode=MODE if task.eval_mode else COLLECTION_MODE, task_name=task.task_name,
                arm_policy=ARM_POLICY if task.eval_mode else ALL_ARM_POLICY,
                hold_condition=HOLD_CONDITION,
                required_arms=sides, qualifying_arms=[side for side in sides if arms[side]["grasp_ok"]],
                height=height, height_threshold=HEIGHT_THRESHOLD,
                height_ok=height_ok, initial_height=task._lift_initial_height, initial_pose=task._lift_initial_pose,
                rise=rise, minimum_rise=MIN_RISE, rise_ok=rise_ok,
                min_normal_force=MIN_NORMAL_FORCE, surface_tolerance=SURFACE_TOLERANCE,
                closing_cos_threshold=CLOSING_COS, pair_cos_threshold=PAIR_COS,
                geometry_checked=geometry_checked, support_contacts=supports,
                unsupported=not supports, arms=arms)


def advance(task):
    """Observe a real step; every joint lift/grasp condition must hold this step."""
    if task._lift_latched:
        return
    dt = finite(task.scene.get_timestep())
    task._lift_tick += 1
    frame = measure(task)
    frame.update(physics_tick=task._lift_tick, physics_dt=dt, required_hold_steps=HOLD_STEPS)
    eligible = bool(frame["height_ok"] and frame["rise_ok"] and grasp_satisfied(frame))
    task._lift_joint_hold_steps = min(task._lift_joint_hold_steps + 1, HOLD_STEPS) if eligible else 0
    task._lift_peak_height = max(task._lift_peak_height, frame["height"])
    task._lift_history.append(frame)
    history = list(task._lift_history)
    count = task._lift_joint_hold_steps
    # Each step in this window satisfies the grasp rule for the current phase.
    # Support contacts remain diagnostic observations and do not veto success.
    task._lift_joint_hold_seconds = sum(f["physics_dt"] for f in history[-count:]) if count else 0.
    successful = list(frame["qualifying_arms"]) if count == HOLD_STEPS else []
    diagnostics = _update_diagnostics(task, frame, count, eligible)
    # History frames contain physical measurements only, never their wrapper or
    # a recursive history. No full-history deepcopy is needed at each step.
    evidence = dict(frame)
    evidence.update(success=bool(successful), successful_arms=successful,
                    temporal_history=history, joint_hold_steps=count,
                    joint_hold_seconds=task._lift_joint_hold_seconds,
                    required_hold_seconds=HOLD_STEPS * dt, peak_height=task._lift_peak_height,
                    diagnostics=diagnostics)
    task.lift_success_evidence = evidence
    task._lift_latched = bool(successful)


def _update_diagnostics(task, frame, count, eligible):
    """Bounded episode summary only; no counter here participates in success."""
    task._lift_rise_streak = task._lift_rise_streak + 1 if frame['rise_ok'] else 0
    task._lift_joint_streak = task._lift_joint_streak + 1 if eligible else 0
    summary = task._lift_diagnostics
    summary['total_physics_steps'] = task._lift_tick
    summary['max_consecutive_rise_steps'] = max(summary['max_consecutive_rise_steps'], task._lift_rise_streak)
    summary['max_consecutive_joint_steps'] = max(summary['max_consecutive_joint_steps'], task._lift_joint_streak)
    summary['peak_rise'] = max(summary['peak_rise'], frame['rise'])
    summary['joint_eligible_frames'] += int(eligible)
    summary['supported_frames'] += int(not frame['unsupported'])
    summary['hold15_frames'] += int(count == HOLD_STEPS)
    reasons = []
    for name, blocked in (('relative_rise', not frame['rise_ok']),
                          ('height', not frame['height_ok']),
                          ('no_qualifying_arm', not frame['qualifying_arms']),
                          ('missing_required_gripper', bool(frame['qualifying_arms']) and not grasp_satisfied(frame))):
        if blocked:
            counts = summary['joint_gate_fail_counts']
            counts[name] = counts.get(name, 0) + 1
            reasons.append(name)
    if not eligible:
        summary['last_rejected_joint_frame'] = dict(
            physics_tick=task._lift_tick, height=frame['height'], rise=frame['rise'],
            reasons=reasons, qualifying_arms=list(frame['qualifying_arms']),
            height_ok=frame['height_ok'], rise_ok=frame['rise_ok'], unsupported=frame['unsupported'],
            geometry_checked=frame['geometry_checked'],
            arms={side: dict(closed=arm['closed'], contact_ok=arm['contact_ok'],
                             pinch_ok=arm['pinch']['ok'], pinch_reason=arm['pinch']['reason'],
                             grasp_ok=arm['grasp_ok'])
                  for side, arm in frame['arms'].items()})
    # Rejection records are replaced, never mutated. Copy only the small mutable
    # counters so later observations cannot change earlier returned evidence.
    return dict(summary, joint_gate_fail_counts=dict(summary['joint_gate_fail_counts']))


def reset(task):
    task.lift_success_evidence = None
    task._lift_tick = 0
    task._lift_joint_hold_steps = 0
    task._lift_joint_hold_seconds = 0.
    task._lift_rise_streak = 0
    task._lift_joint_streak = 0
    task._lift_diagnostics = dict(total_physics_steps=0, max_consecutive_rise_steps=0,
                                  max_consecutive_joint_steps=0, joint_eligible_frames=0, supported_frames=0,
                                  peak_rise=-math.inf, hold15_frames=0,
                                  joint_gate_fail_counts=dict(relative_rise=0, height=0, no_qualifying_arm=0),
                                  last_rejected_joint_frame=None)
    task._lift_history = deque(maxlen=HOLD_STEPS)
    task._lift_peak_height = -math.inf
    task._lift_latched = False
    task._lift_initial_height = None
    if hasattr(task, "_lift_finger_specs"):
        del task._lift_finger_specs


def _validate_measurement(e, task_name):
    """Validate one full physical measurement without trusting temporal counters."""
    assert e['contact_mode'] in (MODE, COLLECTION_MODE)
    expected_policy = ARM_POLICY if e['contact_mode'] == MODE else ALL_ARM_POLICY
    assert e['hold_condition'] == HOLD_CONDITION
    assert e['task_name'] == task_name
    sides = required_arms(task_name)
    assert e['arm_policy'] == expected_policy and e['required_arms'] == sides
    assert set(e['arms']) == set(sides)
    assert finite(e['height_threshold']) == HEIGHT_THRESHOLD
    assert finite(e['minimum_rise']) == MIN_RISE
    assert finite(e['min_normal_force']) == MIN_NORMAL_FORCE
    assert finite(e['surface_tolerance']) == SURFACE_TOLERANCE
    assert e['height_ok'] == (finite(e['height']) > e['height_threshold'])
    assert abs(finite(e['rise']) - (e['height'] - finite(e['initial_height']))) < 1e-9
    assert e['rise_ok'] == (e['rise'] + 1e-9 >= e['minimum_rise'])
    assert e['unsupported'] == (len(e['support_contacts']) == 0)
    dt = finite(e['physics_dt'])
    assert dt > 0
    entity_ids = []
    for a in e['arms'].values():
        assert a['tolerance'] == GRIPPER_HOLD_TOLERANCE and a['joints']
        holding = []
        for j in a['joints']:
            measured, target, command = map(finite, (j['measured'], j['target'], j['command']))
            tol = GRIPPER_HOLD_TOLERANCE
            h = (command < 1 - tol and target < 1 - tol
                 and command <= measured + tol and target <= measured + tol)
            assert j['holding'] == h
            holding.append(h)
        assert a['closed'] == all(holding)
        assert len(a['fingers']) == 2
        for f in a['fingers']:
            entity_ids.append(f['entity_id'])
            assert f['geometric_point_count'] == len(f['contacts'])
            accepted = []
            for p in f['contacts']:
                assert abs(finite(p['normal_force']) - finite(p['normal_impulse']) / dt) < 1e-7
                assert abs(finite(p['closing_cos']) - dot(vector(p['object_normal']), vector(f['closing_direction']))) < 1e-6
                surface = (p['surface_distance'] is not None and finite(p['surface_distance']) <= e['surface_tolerance']
                           and finite(p['surface_normal_alignment']) >= CLOSING_COS)
                assert p['surface_ok'] == surface
                okay = bool(e['geometry_checked'] and p['normal_impulse'] > IMPULSE_EPS
                            and p['closing_cos'] >= CLOSING_COS and surface)
                assert p['accepted'] == okay
                if okay:
                    accepted.append(p)
            total = sum(p['normal_force'] for p in accepted)
            assert abs(finite(f['raw_normal_force']) - sum(p['normal_force'] for p in f['contacts'])) < 1e-7
            assert abs(finite(f['valid_normal_force']) - total) < 1e-7
            assert f['force_ok'] == (total >= e['min_normal_force'])
            if total > 0:
                centroid = [sum(p['normal_force'] * p['position'][k] for p in accepted)/total for k in range(3)]
                normal = unit([sum(p['normal_force'] * p['object_normal'][k] for p in accepted) for k in range(3)])
                assert all(abs(x-y)<1e-7 for x,y in zip(centroid, vector(f['contact_centroid'])))
                assert all(abs(x-y)<1e-7 for x,y in zip(normal, vector(f['contact_normal'])))
        assert a['contact_ok'] == all(f['force_ok'] for f in a['fingers'])
        assert a['pinch'] == pair_evidence(a['fingers'])
        assert a['grasp_ok'] == (a['closed'] and a['contact_ok'] and a['pinch']['ok'])
    assert len(set(entity_ids)) == 2 * len(sides)
    qualifying = [side for side in sides if e['arms'][side]['grasp_ok']]
    assert e['qualifying_arms'] == qualifying
    return qualifying if e['height_ok'] and e['rise_ok'] and grasp_satisfied(e) else []



def validate_evidence(row, required_hold_steps=HOLD_STEPS, expected_task=None):
    """Recompute all physical frames and require 15 consecutive joint-valid steps."""
    assert type(required_hold_steps) is int and required_hold_steps == HOLD_STEPS
    e = row['lift_success_evidence']
    task_name = row['task_name'] if expected_task is None else expected_task
    assert row['task_name'] == e['task_name'] == task_name
    sides = required_arms(task_name)
    assert type(e['required_hold_steps']) is int and e['required_hold_steps'] == HOLD_STEPS
    assert e['hold_condition'] == HOLD_CONDITION
    tick = e['physics_tick']
    assert type(tick) is int and tick > 0
    assert abs(finite(e['required_hold_seconds']) - HOLD_STEPS * finite(e['physics_dt'])) < 1e-9
    history = e['temporal_history']
    assert type(history) is list and len(history) == min(tick, HOLD_STEPS)
    json.dumps(e['diagnostics'], allow_nan=False)
    assert not {'best_hold_seconds', 'rise_hold_steps', 'rise_hold_seconds'} & set(e)
    assert all('hold_steps' not in arm and 'hold_seconds' not in arm for arm in e['arms'].values())
    # Current image/evidence and the last saved physical frame must agree.
    assert {key: e[key] for key in history[-1]} == history[-1]
    constants = ('contact_mode', 'task_name', 'arm_policy', 'required_arms', 'hold_condition',
                 'height_threshold', 'initial_height', 'initial_pose', 'minimum_rise',
                 'min_normal_force', 'surface_tolerance', 'closing_cos_threshold',
                 'pair_cos_threshold', 'required_hold_steps')
    identities = lambda frame: {
        side: [(f['entity_id'], f['name'], f['geometry']) for f in frame['arms'][side]['fingers']]
        for side in sides}
    expected_identities = identities(e)
    eligible_frames = []
    for expected_tick, frame in zip(range(tick - len(history) + 1, tick + 1), history):
        assert type(frame) is dict
        assert not {'temporal_history', 'success', 'successful_arms', 'best_hold_seconds',
                    'peak_height', 'rise_hold_steps', 'rise_hold_seconds',
                    'joint_hold_steps', 'joint_hold_seconds', 'diagnostics'} & set(frame)
        assert type(frame['physics_tick']) is int and frame['physics_tick'] == expected_tick
        assert all(frame[key] == e[key] for key in constants)
        assert identities(frame) == expected_identities
        assert all('hold_steps' not in arm and 'hold_seconds' not in arm for arm in frame['arms'].values())
        eligible_frames.append(bool(_validate_measurement(frame, task_name)))
    current_eligible = _validate_measurement(e, task_name)
    count, seconds = 0, 0.
    for frame, eligible in zip(reversed(history), reversed(eligible_frames)):
        if not eligible:
            break
        count += 1
        seconds += finite(frame['physics_dt'])
    assert type(e['joint_hold_steps']) is int and e['joint_hold_steps'] == count
    assert abs(finite(e['joint_hold_seconds']) - seconds) < 1e-9
    successful = current_eligible if count == HOLD_STEPS else []
    assert e['successful_arms'] == successful
    assert e['success'] == bool(successful) == row['success']
