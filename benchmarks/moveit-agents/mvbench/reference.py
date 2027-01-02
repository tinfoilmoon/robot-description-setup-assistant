"""The evaluator's own reference submission of an instance (L2-L4).

    write(spec, inputs_dir, output_dir)

A complete delivery as DELIVERY.md asks for it: a description package (URDF via xacro, the
input meshes, collision boxes, inertials, a ros2_control tag with mock hardware) and a MoveIt
package (SRDF, kinematics, joint limits with accelerations, OMPL, controllers, RViz, one
launch file), with delivery.json and README.md. It is written from the specification with
this file's own code, not with RDSA. The evaluator runs it through every gate before any
trial: a scenario it does not pass is dropped, and the negative controls are corruptions of
it. It is never shown to an agent.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from . import geometry as g
from .truth import Truth

D = math.radians


def _origin(m: np.ndarray) -> str:
    xyz, rpy = g.to_xyz_rpy(m)
    f = lambda v: f"{v:.12g}" if abs(v) > 1e-15 else "0"  # noqa: E731
    return (f'<origin xyz="{" ".join(f(v) for v in xyz)}" '
            f'rpy="{" ".join(f(v) for v in rpy)}"/>')


def _inertial(body: dict[str, Any], to_link: np.ndarray) -> str:
    drawing = g.pose(body["drawing_frame"]["xyz_m"],
                     [D(v) for v in body["drawing_frame"]["rpy_deg"]])
    frame = to_link @ drawing
    com = frame @ g.trans(*body["com_m"])
    i = body["inertia_kg_m2"]
    return (f'    <inertial>{_origin(com)}<mass value="{body["mass_kg"]:.10g}"/>'
            f'<inertia ixx="{i[0][0]:.10g}" ixy="{i[0][1]:.10g}" ixz="{i[0][2]:.10g}" '
            f'iyy="{i[1][1]:.10g}" iyz="{i[1][2]:.10g}" izz="{i[2][2]:.10g}"/></inertial>\n')


def _link(name: str, spec: dict[str, Any], to_link: np.ndarray, pkg: str) -> str:
    """A link whose body frame (the specification's) is to_link in the URDF link frame."""
    body = spec["bodies"].get(name)
    if body is None:
        return f'  <link name="{name}"/>\n'
    drawing = g.pose(body["drawing_frame"]["xyz_m"],
                     [D(v) for v in body["drawing_frame"]["rpy_deg"]])
    fmt = body["format"]
    # COLLADA states its own unit and the mesh loaders apply it; STL and OBJ carry none
    scale = 1.0 if fmt == "dae" else g.UNITS[body["unit"]]
    out = [f'  <link name="{name}">\n',
           f'    <visual>{_origin(to_link @ drawing)}<geometry><mesh '
           f'filename="package://{pkg}/meshes/{name}.{fmt}" '
           f'scale="{scale:g} {scale:g} {scale:g}"/></geometry></visual>\n']
    for b in body["boxes"]:
        box = g.Box.from_dict(b)
        s = " ".join(f"{v:.10g}" for v in box.size)
        out.append(f'    <collision>{_origin(to_link @ box.pose)}<geometry><box size="{s}"/>'
                   f'</geometry></collision>\n')
    out.append(_inertial(body, to_link))
    out.append("  </link>\n")
    return "".join(out)


def _joint(name: str, kind: str, parent: str, child: str, origin: np.ndarray,
           axis: tuple[float, float, float] | None = None, limit: dict[str, float] | None = None,
           mimic: str | None = None) -> str:
    out = [f'  <joint name="{name}" type="{kind}"><parent link="{parent}"/>'
           f'<child link="{child}"/>{_origin(origin)}']
    if axis:
        out.append(f'<axis xyz="{axis[0]:g} {axis[1]:g} {axis[2]:g}"/>')
    if limit:
        out.append(f'<limit lower="{limit["lower"]:.10g}" upper="{limit["upper"]:.10g}" '
                   f'velocity="{limit["velocity"]:.10g}" effort="{limit["effort"]:.10g}"/>')
    if mimic:
        out.append(f'<mimic joint="{mimic}" multiplier="1" offset="0"/>')
    out.append("</joint>\n")
    return "".join(out)


def urdf(spec: dict[str, Any], pkg: str) -> str:
    """The robot as one URDF, links named as DELIVERY.md asks."""
    t = Truth(spec)
    lim = t.limits()
    arm = spec["arm"]
    mount = spec["mount"]
    gr = spec["gripper"]
    standard = arm["convention"] == "standard"
    eye = np.eye(4)
    parts = [f'<?xml version="1.0"?>\n<robot name="{spec["robot_name"]}">\n',
             '  <link name="world"/>\n']
    if mount["rail"]:
        r = mount["rail"]
        parts += [_link("rail", spec, eye, pkg),
                  _joint("rail_fixed", "fixed", "world", "rail", eye),
                  _link("carriage", spec, eye, pkg),
                  _joint("rail", "prismatic", "rail", "carriage",
                         g.trans(0, 0, r["rail_size_m"][2]),
                         (1, 0, 0), lim["rail"]),
                  _link("pedestal", spec, eye, pkg),
                  _joint("pedestal_fixed", "fixed", "carriage", "pedestal",
                         g.trans(0, 0, r["carriage_size_m"][2]))]
    else:
        parts += [_link("pedestal", spec, eye, pkg),
                  _joint("pedestal_fixed", "fixed", "world", "pedestal",
                         g.trans(*mount["pedestal_xyz_m"]))]
    parts += [_link("base_link", spec, eye, pkg),
              _joint("base_fixed", "fixed", "pedestal", "base_link",
                     g.trans(0, 0, mount["pedestal_size_m"][2])
                     @ g.rot_z(D(mount["base_yaw_deg"])))]
    # URDF frame of link i: on joint i's axis, turning about its z.
    parent, prev_tail = "base_link", eye  # prev_tail: DH frame i-1 in the URDF frame of link i-1
    tails = {}
    for i, j in enumerate(arm["joints"], start=1):
        a, alpha, d, off = j["a_m"], D(j["alpha_deg"]), j["d_m"], D(j["theta_offset_deg"])
        if standard:
            origin = prev_tail @ g.rot_z(off)
            tail = g.trans(0, 0, d) @ g.trans(a, 0, 0) @ g.rot_x(alpha)
        else:
            origin = prev_tail @ g.rot_x(alpha) @ g.trans(a, 0, 0) @ g.rot_z(off) @ g.trans(0, 0, d)
            tail = eye
        link = f"link_{i}"
        parts.append(_link(link, spec, tail, pkg))
        parts.append(_joint(j["name"], "revolute", parent, link, origin,
                            (0, 0, j["direction"]), lim[j["name"]]))
        parent, prev_tail, tails[link] = link, tail, tail
    flange = tails["link_6"] @ g.pose(arm["flange"]["xyz_m"],
                                      [D(v) for v in arm["flange"]["rpy_deg"]])
    parts += ['  <link name="flange"/>\n',
              _joint("flange_fixed", "fixed", "link_6", "flange", flange)]
    palm = eye
    if gr["adapter"]:
        th = gr["adapter"]["size_m"][2]
        parts += [_link("adapter", spec, eye, pkg),
                  _joint("adapter_fixed", "fixed", "flange", "adapter", g.trans(0, 0, th))]
        m = gr["adapter"]["mount"]
        palm = g.pose(m["xyz_m"], [D(v) for v in m["rpy_deg"]]) @ g.trans(0, 0, th)
    pz = gr["palm_size_m"][2]
    tip = gr["finger_size_m"][2] - gr["pad_inset_m"]
    half = gr["closed_gap_m"] / 2
    parts += [_link("palm", spec, eye, pkg), _joint("palm_fixed", "fixed", "flange", "palm", palm),
              _link("finger_left", spec, eye, pkg),
              _joint("finger_left_joint", "prismatic", "palm", "finger_left",
                     g.trans(0, half, pz), (0, 1, 0), lim["finger_left_joint"]),
              _link("finger_right", spec, eye, pkg),
              _joint("finger_right_joint", "prismatic", "palm", "finger_right",
                     g.trans(0, -half, pz), (0, -1, 0), lim["finger_left_joint"],
                     mimic="finger_left_joint"),
              '  <link name="pad_left"/>\n',
              _joint("pad_left_fixed", "fixed", "finger_left", "pad_left", g.trans(0, 0, tip)),
              '  <link name="pad_right"/>\n',
              _joint("pad_right_fixed", "fixed", "finger_right", "pad_right", g.trans(0, 0, tip)),
              '  <link name="tcp"/>\n',
              _joint("tcp_fixed", "fixed", "palm", "tcp", g.trans(0, 0, pz + tip))]
    return "".join(parts)


def _control(spec: dict[str, Any]) -> str:
    t = Truth(spec)
    home = t.home()
    out = ['  <ros2_control name="mock" type="system">\n    <hardware>'
           '<plugin>mock_components/GenericSystem</plugin></hardware>\n']
    for j in t.joints():
        out.append(f'    <joint name="{j}"><command_interface name="position"/>'
                   f'<state_interface name="position"><param name="initial_value">'
                   f'{home.get(j, 0.0):.10g}</param></state_interface>'
                   f'<state_interface name="velocity"/></joint>\n')
    out.append('    <joint name="finger_right_joint"><state_interface name="position"/>'
               '<state_interface name="velocity"/></joint>\n')
    out.append("  </ros2_control>\n")
    return "".join(out)


def _srdf(spec: dict[str, Any]) -> str:
    t = Truth(spec)
    home = t.home()
    arm_joints = [j for j in t.joints() if j != "finger_left_joint"]
    base = "rail" if spec["mount"]["rail"] else "base_link"
    out = [f'<?xml version="1.0"?>\n<robot name="{spec["robot_name"]}">\n',
           f'  <group name="arm"><chain base_link="{base}" tip_link="tcp"/></group>\n',
           '  <group name="gripper"><joint name="finger_left_joint"/>'
           '<joint name="finger_right_joint"/></group>\n',
           '  <group_state name="home" group="arm">' +
           "".join(f'<joint name="{j}" value="{home[j]:.10g}"/>' for j in arm_joints) +
           "</group_state>\n",
           f'  <group_state name="open" group="gripper"><joint name="finger_left_joint" '
           f'value="{spec["gripper"]["stroke_per_jaw_m"]:.10g}"/></group_state>\n',
           '  <group_state name="closed" group="gripper"><joint name="finger_left_joint" '
           'value="0"/></group_state>\n',
           '  <end_effector name="hand" parent_link="palm" group="gripper" '
           'parent_group="arm"/>\n']
    for pair, reason in disabled_pairs(spec):
        a, b = sorted(pair)
        out.append(f'  <disable_collisions link1="{a}" link2="{b}" reason="{reason}"/>\n')
    out.append("</robot>\n")
    return "".join(out)


FULL_EXCLUSION_SAMPLES = 30000
EXCLUSION_SAMPLES = FULL_EXCLUSION_SAMPLES  # tests lower it: most do not need the exclusions


def disabled_pairs(spec: dict[str, Any], samples: int | None = None,
                   seed: int = 0) -> list[tuple[frozenset[str], str]]:
    """What the reference excludes: adjacent bodies, and pairs that never touch in `samples`
    random states within the limits (as the MoveIt Setup Assistant does). Enough samples that
    a pair touching in 1 of 4000 states (gate 5's test) is found: 3000 missed such pairs."""
    samples = EXCLUSION_SAMPLES if samples is None else samples
    t = Truth(spec)
    links = list(spec["bodies"])
    adjacent = t.adjacent()
    lim = t.limits()
    rng = np.random.default_rng(seed)
    left = {frozenset((a, b)) for i, a in enumerate(links) for b in links[i + 1:]} - adjacent
    seen: set[frozenset[str]] = set()
    for _ in range(samples):
        if not left:
            break
        q = {j: rng.uniform(v["lower"], v["upper"]) for j, v in lim.items()}
        by: dict[str, list[g.Box]] = {}
        for link, b in t.boxes(q):
            by.setdefault(link, []).append(b)
        # bounding spheres first: the exact box test only for pairs that can touch
        ball = {link: [(b.pose[:3, 3], float(np.linalg.norm(b.size)) / 2) for b in bs]
                for link, bs in by.items()}
        hit = set()
        for p in left:
            a, b = tuple(p)
            for (ca, ra), x in zip(ball.get(a, []), by.get(a, []), strict=True):
                if any(np.linalg.norm(ca - cb) <= ra + rb and g.boxes_overlap(x, y)
                       for (cb, rb), y in zip(ball.get(b, []), by.get(b, []), strict=True)):
                    hit.add(p)
                    break
        seen |= hit
        left -= hit
    out = [(p, "Adjacent") for p in sorted(adjacent, key=sorted)]
    for i, a in enumerate(links):
        for b in links[i + 1:]:
            p = frozenset((a, b))
            if p not in adjacent and p not in seen:
                out.append((p, "Never"))
    return out


def _yaml_limits(spec: dict[str, Any]) -> str:
    t = Truth(spec)
    out = ["default_velocity_scaling_factor: 0.5", "default_acceleration_scaling_factor: 0.5",
           "joint_limits:"]
    for j, v in t.limits().items():
        out += [f"  {j}:", "    has_velocity_limits: true",
                f"    max_velocity: {float(v['velocity'])!r}",
                "    has_acceleration_limits: true",
                f"    max_acceleration: {float(v['acceleration'])!r}"]
    # MoveIt declares these parameters as doubles: an integer such as 3 stops move_group
    return "\n".join(out) + "\n"


def _controllers(spec: dict[str, Any]) -> tuple[str, str]:
    t = Truth(spec)
    arm = [j for j in t.joints() if j != "finger_left_joint"]
    ros2 = f"""controller_manager:
  ros__parameters:
    update_rate: 100
    joint_state_broadcaster:
      type: joint_state_broadcaster/JointStateBroadcaster
    arm_controller:
      type: joint_trajectory_controller/JointTrajectoryController
    gripper_controller:
      type: joint_trajectory_controller/JointTrajectoryController
arm_controller:
  ros__parameters:
    joints: [{", ".join(arm)}]
    command_interfaces: [position]
    state_interfaces: [position, velocity]
    allow_nonzero_velocity_at_trajectory_end: false
gripper_controller:
  ros__parameters:
    joints: [finger_left_joint]
    command_interfaces: [position]
    state_interfaces: [position, velocity]
    allow_nonzero_velocity_at_trajectory_end: false
"""
    manager = "moveit_simple_controller_manager/MoveItSimpleControllerManager"
    moveit = f"""moveit_controller_manager: {manager}
moveit_simple_controller_manager:
  controller_names: [arm_controller, gripper_controller]
  arm_controller:
    type: FollowJointTrajectory
    action_ns: follow_joint_trajectory
    default: true
    joints: [{", ".join(arm)}]
  gripper_controller:
    type: FollowJointTrajectory
    action_ns: follow_joint_trajectory
    default: true
    joints: [finger_left_joint]
trajectory_execution:
  allowed_execution_duration_scaling: 2.0
  allowed_goal_duration_margin: 1.0
  allowed_start_tolerance: 0.01
"""
    return ros2, moveit


OMPL = """planning_plugins:
  - ompl_interface/OMPLPlanner
request_adapters:
  - default_planning_request_adapters/ResolveConstraintFrames
  - default_planning_request_adapters/ValidateWorkspaceBounds
  - default_planning_request_adapters/CheckStartStateBounds
  - default_planning_request_adapters/CheckStartStateCollision
response_adapters:
  - default_planning_response_adapters/AddTimeOptimalParameterization
  - default_planning_response_adapters/ValidateSolution
  - default_planning_response_adapters/DisplayMotionPath
start_state_max_bounds_error: 0.1
planner_configs:
  RRTConnectkConfigDefault:
    type: geometric::RRTConnect
    range: 0.0
arm:
  default_planner_config: RRTConnectkConfigDefault
  planner_configs: [RRTConnectkConfigDefault]
  longest_valid_segment_fraction: 0.005
gripper:
  default_planner_config: RRTConnectkConfigDefault
  planner_configs: [RRTConnectkConfigDefault]
"""

KINEMATICS = """arm:
  kinematics_solver: kdl_kinematics_plugin/KDLKinematicsPlugin
  kinematics_solver_search_resolution: 0.005
  kinematics_solver_timeout: 0.2
"""

LAUNCH = '''"""Mock hardware, controllers, move_group (executing), RViz unless use_rviz:=false."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from moveit_configs_utils import MoveItConfigsBuilder
import os
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    share = get_package_share_directory("@MOVEIT@")
    desc = get_package_share_directory("@DESC@")
    config = (MoveItConfigsBuilder("@ROBOT@", package_name="@MOVEIT@")
              .robot_description(file_path=os.path.join(desc, "urdf", "@ROBOT@.urdf.xacro"))
              .robot_description_semantic(file_path="config/@ROBOT@.srdf")
              .robot_description_kinematics(file_path="config/kinematics.yaml")
              .joint_limits(file_path="config/joint_limits.yaml")
              .trajectory_execution(file_path="config/moveit_controllers.yaml")
              .planning_pipelines(pipelines=["ompl"], default_planning_pipeline="ompl")
              .to_moveit_configs())
    controllers = os.path.join(share, "config", "ros2_controllers.yaml")
    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher",
               parameters=[config.robot_description])
    control = Node(package="controller_manager", executable="ros2_control_node",
                   parameters=[controllers],
                   remappings=[("~/robot_description", "/robot_description")])
    spawn = Node(package="controller_manager", executable="spawner",
                 arguments=["joint_state_broadcaster", "arm_controller", "gripper_controller",
                            "--controller-manager", "/controller_manager"])
    move_group = Node(package="moveit_ros_move_group", executable="move_group", output="screen",
                      parameters=[config.to_dict(), {"publish_robot_description_semantic": True}])
    rviz = Node(package="rviz2", executable="rviz2",
                condition=IfCondition(LaunchConfiguration("use_rviz")),
                arguments=["-d", os.path.join(share, "config", "view.rviz")],
                parameters=[config.robot_description, config.robot_description_semantic,
                            config.robot_description_kinematics, config.planning_pipelines,
                            config.joint_limits])
    after = RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[move_group, rviz]))
    return LaunchDescription([DeclareLaunchArgument("use_rviz", default_value="true"),
                              rsp, control, spawn, after])
'''

RVIZ = """Panels:
  - Class: rviz_common/Displays
    Name: Displays
Visualization Manager:
  Class: ""
  Displays:
    - Class: rviz_default_plugins/Grid
      Name: Grid
      Enabled: true
    - Class: moveit_rviz_plugin/MotionPlanning
      Name: MotionPlanning
      Enabled: true
      Move Group Namespace: ""
      Robot Description: robot_description
      Planning Scene Topic: /monitored_planning_scene
  Global Options:
    Fixed Frame: world
  Views:
    Current:
      Class: rviz_default_plugins/Orbit
      Distance: @DISTANCE@
      Focal Point: {X: @FOCUS_X@, Y: 0, Z: 0.7}
      Pitch: 0.45
      Yaw: 0.8
Window Geometry:
  Width: 1600
  Height: 1000
  X: 0
  Y: 0
"""


def _package_xml(name: str, deps: list[str], cmake: bool = True) -> str:
    d = "".join(f"  <exec_depend>{x}</exec_depend>\n" for x in deps)
    return f"""<?xml version="1.0"?>
<package format="3">
  <name>{name}</name>
  <version>0.1.0</version>
  <description>Benchmark m1 reference submission</description>
  <maintainer email="bench@example.com">mvbench</maintainer>
  <license>CC0-1.0</license>
  <buildtool_depend>ament_cmake</buildtool_depend>
{d}  <export><build_type>ament_cmake</build_type></export>
</package>
"""


def _cmake(name: str, dirs: list[str]) -> str:
    return (f"cmake_minimum_required(VERSION 3.8)\nproject({name})\nfind_package(ament_cmake "
            f"REQUIRED)\ninstall(DIRECTORY {' '.join(dirs)} DESTINATION share/${{PROJECT_NAME}})"
            f"\nament_package()\n")


def write(spec: dict[str, Any], inputs_dir: Path, output_dir: Path) -> Path:
    """Write the reference delivery into output_dir (created). Returns delivery.json."""
    if spec["level"] not in ("L2", "L3", "L4"):
        raise ValueError("the reference covers L2-L4")
    name = spec["robot_name"]
    desc, moveit = f"{name}_description", f"{name}_moveit_config"
    src = Path(output_dir) / "ws" / "src"
    d = src / desc
    (d / "urdf").mkdir(parents=True)
    (d / "meshes").mkdir()
    for link, body in spec["bodies"].items():
        shutil.copy(Path(inputs_dir) / "meshes" / "visual" / f"{link}.{body['format']}",
                    d / "meshes" / f"{link}.{body['format']}")
    text = urdf(spec, desc)
    xacro = text.replace(f'<robot name="{name}">',
                         f'<robot name="{name}" xmlns:xacro="http://www.ros.org/wiki/xacro">', 1)
    xacro = xacro.replace("</robot>", "") + _control(spec) + "</robot>\n"
    (d / "urdf" / f"{name}.urdf.xacro").write_text(xacro)
    (d / "package.xml").write_text(_package_xml(desc, ["xacro"]))
    (d / "CMakeLists.txt").write_text(_cmake(desc, ["urdf", "meshes"]))
    m = src / moveit
    (m / "config").mkdir(parents=True)
    (m / "launch").mkdir()
    (m / "config" / f"{name}.srdf").write_text(_srdf(spec))
    (m / "config" / "kinematics.yaml").write_text(KINEMATICS)
    (m / "config" / "joint_limits.yaml").write_text(_yaml_limits(spec))
    (m / "config" / "ompl_planning.yaml").write_text(OMPL)
    ros2, mv = _controllers(spec)
    (m / "config" / "ros2_controllers.yaml").write_text(ros2)
    (m / "config" / "moveit_controllers.yaml").write_text(mv)
    rail = spec["mount"]["rail"]
    view = RVIZ.replace("@DISTANCE@", "6.5" if rail else "3.5")
    view = view.replace("@FOCUS_X@", f"{rail['length_m'] / 2:g}" if rail else "0.3")
    (m / "config" / "view.rviz").write_text(view)
    (m / "launch" / "bringup.launch.py").write_text(
        LAUNCH.replace("@MOVEIT@", moveit).replace("@DESC@", desc).replace("@ROBOT@", name))
    (m / "package.xml").write_text(_package_xml(moveit, [
        desc, "moveit_ros_move_group", "moveit_kinematics", "moveit_planners_ompl",
        "moveit_simple_controller_manager", "moveit_configs_utils", "moveit_ros_visualization",
        "robot_state_publisher", "controller_manager", "joint_state_broadcaster",
        "joint_trajectory_controller", "rviz2", "xacro"]))
    (m / "CMakeLists.txt").write_text(_cmake(moveit, ["config", "launch"]))
    manifest = {
        "schema": "delivery-1", "robot_name": name,
        "launch": {"package": moveit, "file": "bringup.launch.py", "args": {"use_rviz": "false"}},
        "urdf": {"package": desc, "path": f"urdf/{name}.urdf.xacro", "xacro_args": {}},
        "srdf": {"package": moveit, "path": f"config/{name}.srdf", "xacro_args": {}},
        "rviz_config": {"package": moveit, "path": "config/view.rviz"},
        "planning": {"arm_group": "arm", "gripper_group": "gripper",
                     "arm_controller": "arm_controller", "gripper_controller": "gripper_controller",
                     "planning_frame": "world", "tcp_link": "tcp", "flange_link": "flange",
                     "base_link": "base_link"},
        "gripper": {"open": {"finger_left_joint": spec["gripper"]["stroke_per_jaw_m"]},
                    "closed": {"finger_left_joint": 0.0}},
        "verified": dict.fromkeys(("build", "kinematics", "mass_properties", "collision",
                                   "moveit_launch", "planning", "execution", "pick_and_place"),
                                  "NOT_RUN"),
        "evidence": {}, "issues": [], "engineering_ready": True}
    out = Path(output_dir)
    (out / "delivery.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "README.md").write_text(
        f"# {name}\n\n```bash\ncd ws && colcon build --parallel-workers 1\n"
        "source install/setup.bash\n"
        f"ros2 launch {moveit} bringup.launch.py use_rviz:=false\n```\n")
    return out / "delivery.json"
