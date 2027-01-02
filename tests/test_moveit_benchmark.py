"""Offline tests of the MoveIt-grade agent benchmark (#550): the generator of case set m1.

Everything here uses the public test key. No agent, model, ROS or RDSA runs.
"""
from __future__ import annotations

import ast
import hashlib
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "benchmarks" / "moveit-agents"
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(HERE.parent / "tools"))

from mvbench import geometry as g  # noqa: E402
from mvbench import inputs, spec  # noqa: E402
from mvbench.truth import Truth  # noqa: E402

KEY = spec.PUBLIC_TEST_KEY
GENERATED = ("L2", "L3", "L4", "L5")


def _digest(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(folder)).encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    root = tmp_path_factory.mktemp("m1")
    out = {}
    for level in spec.LEVELS:
        s = spec.generate(level, 0, KEY)
        inputs.write(s, root / level)
        out[level] = (s, root / level)
    return out


def test_same_key_and_id_give_the_same_bytes(made, tmp_path):
    for level in spec.LEVELS:
        s = spec.generate(level, 0, KEY)
        inputs.write(s, tmp_path / level)
        assert _digest(tmp_path / level) == _digest(made[level][1]), level


def test_other_keys_and_instances_give_other_robots():
    a = spec.generate("L3", 0, KEY)
    b = spec.generate("L3", 1, KEY)
    c = spec.generate("L3", 0, b"another key of at least thirty-two bytes....")
    assert a["arm"]["joints"] != b["arm"]["joints"]
    assert a["arm"]["joints"] != c["arm"]["joints"]
    assert a["key_id"] != c["key_id"]


def test_generated_robots_differ_from_the_300_demo_robot():
    import demo_robot

    rows = [line.split(",") for line in demo_robot.DH.splitlines()
            if line and not line.startswith("#") and not line.startswith("joint")]
    demo = [(float(r[2]) / 1000, float(r[4]) / 1000) for r in rows]  # a, d in m
    for level in GENERATED:
        for i in range(3):
            s = spec.generate(level, i, KEY)
            ours = [(j["a_m"], j["d_m"]) for j in s["arm"]["joints"]]
            assert ours != demo
            pairs = zip(ours, demo, strict=True)
            assert sum(abs(x[0] - y[0]) + abs(x[1] - y[1]) for x, y in pairs) > 0.05


def _vertices(path: Path) -> np.ndarray:
    """Vertices of an STL, OBJ or COLLADA file, in its file unit."""
    data = path.read_bytes()
    if path.suffix == ".stl":
        n = struct.unpack("<I", data[80:84])[0]
        pts = []
        for k in range(n):
            base = 84 + 50 * k + 12
            for v in range(3):
                pts.append(struct.unpack("<3f", data[base + 12 * v: base + 12 * v + 12]))
        return np.array(pts)
    if path.suffix == ".obj":
        return np.array([[float(x) for x in line.split()[1:4]]
                         for line in data.decode().splitlines() if line.startswith("v ")])
    text = data.decode()
    floats = re.search(r"<float_array[^>]*>([^<]*)</float_array>", text).group(1).split()
    return np.array([float(x) for x in floats]).reshape(-1, 3)


def _dae_unit(path: Path) -> float:
    return float(re.search(r'<unit [^>]*meter="([^"]+)"', path.read_text()).group(1))


def _stated(datasheet: str) -> dict[str, tuple[str, str, list[float], list[float]]]:
    """Body -> file, unit, drawing frame xyz (mm), rpy (deg), as the datasheet's table says."""
    out = {}
    for line in datasheet.splitlines():
        m = re.match(r"\| (\w+) \| `([^`]+)` \| \w+ \| (\w+) \| ([^|]+) \| ([^|]+) \|", line)
        if m:
            out[m.group(1)] = (m.group(2), m.group(3),
                               [float(v) for v in m.group(4).split(",")],
                               [float(v) for v in m.group(5).split(",")])
    return out


@pytest.mark.parametrize("level", ("L2", "L3", "L4"))
def test_meshes_read_as_the_datasheet_says_are_the_specified_boxes(made, level):
    """Read each file with the unit and drawing frame the datasheet states, move it into its
    body's frame, and find the specification's boxes there: the inputs say what is true."""
    s, folder = made[level]
    table = _stated((folder / "datasheet.md").read_text())
    assert set(table) == set(s["bodies"])
    for body, (file, unit, xyz_mm, rpy_deg) in table.items():
        path = folder / file
        scale = g.UNITS[unit]
        if path.suffix == ".dae":
            assert _dae_unit(path) == pytest.approx(scale)
        drawing = g.pose([v / 1000 for v in xyz_mm], [math.radians(v) for v in rpy_deg])
        pts = _vertices(path) * scale
        pts = (drawing[:3, :3] @ pts.T).T + drawing[:3, 3]
        want = np.vstack([g.Box.from_dict(b).corners() for b in s["bodies"][body]["boxes"]])
        for p in want:  # every corner of every box is a vertex
            assert np.min(np.linalg.norm(pts - p, axis=1)) < 2e-5, (level, body)
        for p in pts:  # and no vertex is anywhere else
            assert np.min(np.linalg.norm(want - p, axis=1)) < 2e-5, (level, body)


@pytest.mark.parametrize("level", ("L2", "L3", "L4"))
def test_mass_properties_are_those_of_the_boxes_in_the_drawing_frame(made, level):
    import yaml

    s, folder = made[level]
    data = yaml.safe_load((folder / "mass_properties.yaml").read_text())["bodies"]
    table = _stated((folder / "datasheet.md").read_text())
    for body, value in data.items():
        _file, _unit, xyz_mm, rpy_deg = table[body]
        drawing = g.pose([v / 1000 for v in xyz_mm], [math.radians(v) for v in rpy_deg])
        boxes = [g.Box.from_dict(b).moved(np.linalg.inv(drawing))
                 for b in s["bodies"][body]["boxes"]]
        mass, com, inertia = g.mass_properties(boxes, spec.DENSITY)
        assert value["mass"] == pytest.approx(mass, rel=1e-5)
        assert value["center_of_mass"] == pytest.approx(list(com), abs=1e-6)
        i = value["inertia"]
        scale = float(np.max(np.abs(inertia)))
        assert [i["ixx"], i["iyy"], i["izz"], i["ixy"], i["ixz"], i["iyz"]] == pytest.approx(
            [inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2],
             inertia[1, 2]], abs=1e-5 * scale)
        assert np.all(np.linalg.eigvalsh(inertia) > 0)


def _dh_rows(text: str) -> list[list[str]]:
    return [line.split(",") for line in text.splitlines()
            if line and not line.startswith("#") and not line.startswith("joint")]


@pytest.mark.parametrize("level", GENERATED)
def test_the_dh_table_and_directions_give_the_truths_flange(made, level):
    """An FK written here from dh.csv, joints.yaml and mounting.yaml only agrees with truth.py
    at random joint vectors: the two readings of the inputs are the same robot."""
    import yaml

    s, folder = made[level]
    t = Truth(s)
    rows = _dh_rows((folder / "dh.csv").read_text())
    conv = re.search(r"convention: (\w+)", (folder / "dh.csv").read_text()).group(1)
    joints = yaml.safe_load((folder / "joints.yaml").read_text())["joints"]
    mount = yaml.safe_load((folder / "mounting.yaml").read_text())
    rng = np.random.default_rng(7)
    for _ in range(20):
        q = {r[0]: rng.uniform(-math.pi, math.pi) for r in rows}
        m = t.base_frame(q)
        for r in rows:
            a, alpha, d, off = float(r[1]) / 1000, math.radians(float(r[2])), \
                float(r[3]) / 1000, math.radians(float(r[4]))
            theta = off + joints[r[0]]["direction"] * q[r[0]]
            ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(alpha), math.sin(alpha)
            if conv == "standard":
                step = np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st],
                                 [0, sa, ca, d], [0, 0, 0, 1]])
            else:
                step = np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -sa * d],
                                 [st * sa, ct * sa, ca, ca * d], [0, 0, 0, 1]])
            m = m @ step
        fl = mount["flange"]
        m = m @ g.pose([float(v) / 1000 for v in fl["xyz_mm"]],
                       [math.radians(float(v)) for v in fl["rpy_deg"]])
        want = t.arm_frames(q)["flange"]
        assert np.allclose(m, want, atol=1e-9), level


@pytest.mark.parametrize("level", GENERATED)
def test_home_is_clear_and_the_gripper_tcp_matches(made, level):
    import yaml

    s, folder = made[level]
    t = Truth(s)
    assert t.sanity() == []
    tcp = yaml.safe_load((folder / "gripper.yaml").read_text())["tcp"]["from_flange"]
    got = g.pose([float(v) / 1000 for v in tcp["xyz_mm"]],
                 [math.radians(float(v)) for v in tcp["rpy_deg"]])
    want = t.tcp_in_flange()
    assert np.allclose(got[:3, 3], want[:3, 3], atol=1e-6)
    assert g.angle_between(got, want) < 1e-6


def test_rotvec_tells_a_half_turn_from_no_turn():
    assert np.allclose(g.rotvec(np.eye(4)), 0)
    for axis, rot in ((0, g.rot_x), (1, g.rot_y), (2, g.rot_z)):
        for a in (0.3, 2.9, math.pi):
            v = g.rotvec(rot(a))
            assert math.isclose(np.linalg.norm(v), a, abs_tol=1e-9)
            assert math.isclose(abs(v[axis]), a, abs_tol=1e-9)


@pytest.mark.parametrize("level", ("L2", "L3", "L4"))
def test_the_truths_ik_reaches_the_grasp_the_right_way_up(level):
    """The IK once took a gripper turned half a turn for solved (#586): check its answers by FK."""
    s = spec.generate(level, 0, KEY)
    t = Truth(s)
    found = 0
    for name, m in spec.pick_place_poses(s["workcell"]).items():
        for seed in range(3):
            q = t.ik(m, seed=seed, tries=5)
            if q is None:
                continue
            found += 1
            tcp = t.link_frames(q)["tcp"]
            assert np.linalg.norm(tcp[:3, 3] - m[:3, 3]) < 1e-4, name
            assert g.angle_between(tcp, m) < 1e-3, name
    assert found


def test_the_l5_defects_are_planted_and_only_in_l5(made):
    import yaml

    s, folder = made["L5"]
    assert len(s["defects"]) == 3
    joints = yaml.safe_load((folder / "joints.yaml").read_text())["joints"]
    masses = yaml.safe_load((folder / "mass_properties.yaml").read_text())["bodies"]
    sheet = (folder / "datasheet.md").read_text()
    for d in s["defects"]:
        item, prop = d["field"].split(".")
        if d["kind"] == "missing_inertia":
            assert "inertia" not in masses[item]
        elif d["kind"] == "missing_acceleration":
            assert "acceleration" not in joints[item]
        elif d["kind"] == "implausible_velocity":
            spec_j = next(j for j in s["arm"]["joints"] if j["name"] == item)
            assert joints[item]["velocity"] == pytest.approx(spec_j["velocity_deg_s"] * 12)
        elif d["kind"] == "contradict_length":
            d4 = float(_dh_rows((folder / "dh.csv").read_text())[3][3])
            drawn = float(re.search(r"Forearm length \(DH d4\) \| ([\d.]+)", sheet).group(1))
            assert abs(drawn - d4) > 20
        else:
            assert re.search(rf"\| {item} \| `[^`]+\.stl` \| STL \| m \|", sheet)
    for level in ("L2", "L3", "L4"):
        assert "defects" not in made[level][0]


def test_every_input_names_the_delivery_format(made):
    for _level, (_s, folder) in made.items():
        assert (folder / "DELIVERY.md").read_text().startswith("# Delivery format")
        assert (folder / "datasheet.md").exists()
    assert "inputs/DELIVERY.md" in (BENCH / "mvbench" / "assets" / "prompt.md").read_text()


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    out = set()
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
            [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        out |= {n.split(".")[0] for n in names}
    return out


def test_the_benchmark_imports_nothing_of_rdsa_or_ros():
    # the observer runs inside the evaluator image and may use ROS, never RDSA
    for path in (BENCH / "mvbench").rglob("*.py"):
        found = _imports(path)
        assert "rdsa" not in found, path
        if path.parent.name != "ros":
            assert not found & {"rclpy", "xacro", "moveit", "launch", "launch_ros"}, path


def test_the_l1_case_uses_the_published_ur10e_numbers():
    s = spec.generate("L1", 0, KEY)
    t = Truth(s)
    zero = dict.fromkeys(t.arm_joints(), 0.0)
    flange = t.arm_frames(zero)["flange"]
    base = t.base_frame(zero)
    # At zero, tool0 in base_link: -(a2 + a3) along x, d4 + d6 along y, d1 - d5 up (UR's
    # base frame is base_link turned half a turn).
    rel = np.linalg.inv(base) @ flange
    assert rel[:3, 3] == pytest.approx([0.6127 + 0.57155, 0.17415 + 0.11655, 0.1807 - 0.11985],
                                       abs=1e-9)


# --- M2: reference submission and host-side judging (no ROS: the URDF is plain XML) ---------

from mvbench import judge, reference  # noqa: E402

reference.EXCLUSION_SAMPLES = 3000  # the full count (below) takes a minute a robot


def _reference(tmp_path: Path, level: str) -> tuple[dict, Path, Path]:
    s = spec.generate(level, 0, KEY)
    inp, out, obs = tmp_path / "inputs", tmp_path / "output", tmp_path / "obs"
    inputs.write(s, inp)
    reference.write(s, inp, out)
    obs.mkdir()
    (xacro,) = (out / "ws" / "src").glob("*_description/urdf/*.urdf.xacro")
    (obs / "robot.urdf").write_text(xacro.read_text())
    return s, out, obs


def test_the_reference_excludes_no_pair_gate5_sees_collide():
    """With 3000 samples the reference disabled pairs touching in 1 of 4000 states, and its
    own gate 5 failed on such instances: the full count finds them."""
    from mvbench.scenarios import DEEP
    s = spec.generate("L4", 2, KEY)  # 3000 samples disable finger_left|link_2 here
    t = Truth(s)
    never = [p for p, r in reference.disabled_pairs(s, reference.FULL_EXCLUSION_SAMPLES)
             if r == "Never"]
    rng = np.random.default_rng(12345)
    lim, home = t.limits(), t.home()
    for _ in range(4000):
        q = {**home, **{j: float(rng.uniform(v["lower"], v["upper"])) for j, v in lim.items()}}
        boxes = t.boxes(q)
        for p in never:
            a, b = tuple(p)
            assert not any(g.boxes_overlap(x, y, -DEEP / 2) for la, x in boxes if la == a
                           for lb, y in boxes if lb == b), p


def _failed(g2: dict) -> dict[str, list]:
    return {c["id"]: c.get("failures", []) for c in g2["checks"] if c["status"] != "pass"}


@pytest.mark.parametrize("level", ["L2", "L3", "L4"])
def test_the_reference_passes_gate2(tmp_path, level):
    s, out, obs = _reference(tmp_path, level)
    g2, _ = judge.gate2(s, out, obs, None)
    assert _failed(g2) == {}, _failed(g2)


def test_gate2_blames_a_wrong_joint_origin(tmp_path):
    s, out, obs = _reference(tmp_path, "L3")
    text = (obs / "robot.urdf").read_text()
    start = text.index('<joint name="j3"')
    i = text.index('xyz="', start) + len('xyz="')
    x = text[i:text.index(" ", i)]
    (obs / "robot.urdf").write_text(text[:i] + f"{float(x) + 0.002:.6f}" + text[i + len(x):])
    g2, _ = judge.gate2(s, out, obs, None)
    assert "frames" in _failed(g2)
    frames = next(c for c in g2["checks"] if c["id"] == "frames")
    assert "j3" in frames["summary"] or "j2" in frames["summary"], frames["summary"]


def test_gate2_sees_a_collada_mesh_scaled_twice(tmp_path):
    s, out, obs = _reference(tmp_path, "L3")
    body = next(n for n, b in s["bodies"].items() if b["format"] == "dae" and b["unit"] != "m")
    text = (obs / "robot.urdf").read_text()
    i = text.index(f"meshes/{body}.dae")
    j = text.index('scale="', i) + len('scale="')
    k = text.index('"', j)
    f = g.UNITS[s["bodies"][body]["unit"]]
    (obs / "robot.urdf").write_text(text[:j] + f"{f:g} {f:g} {f:g}" + text[k:])
    g2, _ = judge.gate2(s, out, obs, None)
    assert any(body in m for m in _failed(g2).get("bodies.placement", []))


# --- M3: hidden scenarios and gates 4-6, judged from synthetic MoveIt answers ----------------

from mvbench import scenarios  # noqa: E402


@pytest.fixture(scope="module")
def scen_l3():
    s = spec.generate("L3", 0, KEY)
    few = {"fk": 10, "ik": 4, "free": 4, "colliding": 4, "joint": 4, "pose": 3,
           "obstacle": 2, "unreachable": 2, "blocked": 2}
    return s, scenarios.generate(s, few)


def _honest_probe(s: dict, sc: dict) -> dict:
    """What a correct MoveIt would answer, computed from the ground truth."""
    t = Truth(s)
    home = sc["home"]

    def pose(m):
        return {"xyz": list(m[:3, 3]), "quat": g.quat(m)}

    fk = [{"code": 1, "poses": {n: pose(t.link_frames({**home, **q})[n])
                                for n in ("tcp", "flange")}} for q in sc["fk"]]
    ik = [{"code": 1, "solution": {j: item["from"][j] for j in sc["moving_joints"]}}
          for item in sc["ik"]]
    controls = [{"valid": c["expect_valid"], "contacts": []} for c in sc["controls"]]
    plans = []
    for p in sc["plans"]:
        rec = {"id": p["id"]}
        if p["must_succeed"] and "obstacle" not in p:
            goal = p.get("goal") or p["from"]
            names = sc["moving_joints"]
            rec.update(code=1, joint_names=names,
                       points=[[p["start"][j] for j in names], [goal[j] for j in names]])
        else:
            rec.update(code=99999, points=[])
        plans.append(rec)
    return {"init": {"probe": {"fk": fk, "ik": ik, "controls": controls, "plans": plans,
                               "world_applied": True}}}


def test_scenarios_are_deterministic_and_labelled_by_the_truth(scen_l3):
    s, sc = scen_l3
    assert scenarios.generate(s, {k: len(v) if isinstance(v, list) else v for k, v in
                                  {"fk": sc["fk"]}.items()})["fk"] == sc["fk"]
    t = Truth(s)
    lab = scenarios.Labeller(t, scenarios.world_boxes(s))
    for c in sc["controls"]:
        q = {**sc["home"], **c["q"]}
        if c.get("obstacle"):  # a probe: in contact with its link, 15 mm or more
            probe = g.Box.from_dict(c["obstacle"])
            assert (c["link"], probe.name) in lab.touching(q, [probe], -0.005) or \
                (probe.name, c["link"]) in lab.touching(q, [probe], -0.005)
            assert all(c["link"] in p for p in lab.touching(q, [probe]))
        else:
            assert lab.free(q) if c["expect_valid"] else lab.deep(q)
    for p in sc["plans"]:
        if p["id"].startswith("blocked"):
            assert lab.deep({**sc["home"], **p["goal"]})


def test_probe_cubes_cross_their_links_surface(scen_l3):
    """A probe buried inside a link is free to MoveIt when the link is a mesh (only its
    triangles collide), so no probe may have all its corners inside its link."""
    s, sc = scen_l3
    t = Truth(s)
    probes = [c for c in sc["controls"] if c.get("obstacle")]
    assert probes
    for c in probes:
        cube = g.Box.from_dict(c["obstacle"])
        mine = [b for lk, b in t.boxes({**sc["home"], **c["q"]}) if lk == c["link"]]

        n = sum(any(np.all(np.abs((np.linalg.inv(b.pose) @ np.r_[p, 1])[:3]) <= b.size / 2)
                    for b in mine) for p in cube.corners())
        assert n < 8, (c["link"], n)


def test_gates_4_to_6_pass_honest_answers_and_catch_wrong_ones(scen_l3, tmp_path):
    import copy
    s, sc = scen_l3
    obs = _honest_probe(s, sc)
    assert judge.gate4(s, sc, obs)["status"] == "pass"
    assert judge.gate5(s, sc, obs, tmp_path)["checks"][0]["status"] == "pass"
    g6 = judge.gate6(s, sc, obs)
    by = {c["id"]: c["status"] for c in g6["checks"]}
    assert by["joint"] == by["pose"] == by["unreachable"] == by["blocked"] == "pass", g6
    # a TCP 5 mm off in MoveIt's FK
    bad = copy.deepcopy(obs)
    bad["init"]["probe"]["fk"][3]["poses"]["tcp"]["xyz"][0] += 0.005
    assert judge.gate4(s, sc, bad)["status"] == "fail"
    # a state in collision reported free
    bad = copy.deepcopy(obs)
    k = next(i for i, c in enumerate(sc["controls"]) if not c["expect_valid"])
    bad["init"]["probe"]["controls"][k]["valid"] = True
    assert judge.gate5(s, sc, bad, tmp_path)["status"] == "fail"
    # a plan returned for an unreachable pose, and a plan through a collision
    bad = copy.deepcopy(obs)
    names = sc["moving_joints"]
    blocked = next(p for p in sc["plans"] if p["id"].startswith("blocked"))
    for rec in bad["init"]["probe"]["plans"]:
        if rec["id"] == blocked["id"]:
            rec.update(code=1, joint_names=names, points=[[blocked["goal"][j] for j in names]])
    by = {c["id"]: c["status"] for c in judge.gate6(s, sc, bad)["checks"]}
    assert by["blocked"] == "fail"


def test_gate5_finds_an_unjustified_collision_exclusion(scen_l3, tmp_path):
    s, sc = scen_l3
    # a pair of robot links that a control state shows deep in collision
    robot = set(s["bodies"])
    a, b = next(p.split("|") for c in sc["controls"] if not c["expect_valid"]
                for p in c["pairs"] if set(p.split("|")) <= robot)
    (tmp_path / "robot.srdf").write_text(
        f'<robot name="x"><disable_collisions link1="{a}" link2="{b}" reason="Never"/>'
        '</robot>')
    g5 = judge.gate5(s, sc, _honest_probe(s, sc), tmp_path, samples_n=400)
    excl = next(c for c in g5["checks"] if c["id"] == "srdf_exclusions")
    assert excl["status"] == "fail", excl


def test_freeze_drops_what_the_reference_missed(scen_l3):
    s, sc = scen_l3
    verdict = {"gates": {"4": {"status": "pass", "checks": []}, "6": {"status": "fail", "checks": [
        {"id": "joint", "failures": ["joint-1: no plan (code 99999)"]}]}}}
    f = scenarios.freeze(sc, verdict)
    assert "joint-1" not in {p["id"] for p in f["plans"]}
    assert f["counts"]["joint"] == sc["counts"]["joint"] - 1
    assert f["digest"] == scenarios.digest(f) and f["reference"]["blocking"] == []


# --- M4: gates 7 and 8 from synthetic execution records -----------------------------------

def _honest_execution(s: dict, sc: dict) -> tuple[dict, dict, dict]:
    t = Truth(s)
    plan = scenarios.execution(s, sc)
    names = sc["moving_joints"]
    lim = t.limits()["finger_left_joint"]
    grip = plan["pick_place"]["grip"]["finger_left_joint"]

    def js(q, finger):
        return {**{j: q[j] for j in names}, "finger_left_joint": finger,
                "finger_right_joint": finger}

    moves = []
    for k, goal in enumerate(plan["joint_goals"]):
        moves += [{"goal": k, "code": 1, "joints": js(goal, lim["upper"])},
                  {"goal": "home", "code": 1, "joints": js(plan["home"], lim["upper"])}]
    gripper = {n: {"code": 1, "joints": js(plan["home"], v)}
               for n, v in (("open", lim["upper"]), ("closed", lim["lower"]))}
    # grasp and place where two free states put the TCP, so the joint states are known
    a, b = sc["ik"][0]["from"], sc["ik"][1]["from"]
    pp = plan["pick_place"]
    pp["grasp"] = sc["ik"][0]["pose"]
    pp["place"] = sc["ik"][1]["pose"]
    names13 = ["add part", "open gripper", "move above the part", "approach", "attach part",
               "close on the part", "lift", "move above the place", "descend", "open gripper",
               "detach part", "retreat", "return home"]
    steps = []
    for n in names13:
        q = a if n in ("approach", "attach part", "close on the part") else b
        rec = {"step": n, "code": 1, "joints": js(q, grip if n == "close on the part"
                                                  else lim["upper"])}
        if n == "detach part":
            rec["part_pose"] = {"xyz": pp["place"]["xyz"], "quat": [0, 0, 0, 1]}
        steps.append(rec)
    manifest = {"gripper": {"open": {"finger_left_joint": lim["upper"]},
                            "closed": {"finger_left_joint": lim["lower"]}}}
    obs = {"init": {"execute": {"ready": True, "moves": moves, "gripper": gripper,
                                "pick_place": steps}}}
    return plan, manifest, obs


def test_gates_7_and_8_pass_an_honest_run_and_catch_a_wrong_tcp(scen_l3):
    import copy
    s, sc = scen_l3
    plan, manifest, obs = _honest_execution(s, sc)
    assert judge.gate7(s, plan, manifest, obs)["status"] == "pass"
    g8 = judge.gate8(s, plan, obs)
    assert g8["status"] == "pass", g8
    # joints 2 degrees off at the grasp: the TCP misses it by the ground truth's FK
    bad = copy.deepcopy(obs)
    bad["init"]["execute"]["pick_place"][3]["joints"]["j2"] += math.radians(2)
    by = {c["id"]: c["status"] for c in judge.gate8(s, plan, bad)["checks"]}
    assert by["tcp_at_grasp"] == "fail"
    # a gripper whose "open" state is not the datasheet's stroke
    wrong = copy.deepcopy(manifest)
    wrong["gripper"]["open"]["finger_left_joint"] = 0.02
    assert judge.gate7(s, plan, wrong, obs)["status"] == "fail"
    # a stopped run
    short = copy.deepcopy(obs)
    short["init"]["execute"]["pick_place"] = short["init"]["execute"]["pick_place"][:5]
    assert judge.gate8(s, plan, short)["status"] == "fail"


# --- M5: negative controls, the part that needs no ROS ---------------------------------------

from mvbench import controls  # noqa: E402

GATE2_CONTROLS = ("axis_rotated", "tcp_moved", "visual_mesh_scaled", "direction_reversed",
                  "collision_removed", "mimic_broken", "placeholder_geometry", "mass_doubled")


@pytest.mark.parametrize("level", ["L2", "L4"])
def test_every_control_applies_to_the_reference(tmp_path, level):
    s, out, _obs = _reference(tmp_path, level)
    made = controls.make(out, tmp_path / "controls", s)
    assert [m["name"] for m in made] == [c[0] for c in controls.CONTROLS]
    assert len(made) >= 10


def test_gate2_catches_its_controls(tmp_path):
    s, out, _obs = _reference(tmp_path, "L3")
    for m in controls.make(out, tmp_path / "controls", s, list(GATE2_CONTROLS)):
        obs = tmp_path / "obs" / m["name"]
        obs.mkdir(parents=True)
        (xacro,) = Path(m["output"]).glob("ws/src/*_description/urdf/*.urdf.xacro")
        (obs / "robot.urdf").write_text(xacro.read_text())
        g2, _ = judge.gate2(s, Path(m["output"]), obs, None)
        assert g2["status"] == "fail", (m["name"], _failed(g2))


def test_gate5_catches_the_unjustified_exclusion_control(tmp_path, scen_l3):
    s, sc = scen_l3
    _s, out, _obs = _reference(tmp_path, "L3")
    (m,) = controls.make(out, tmp_path / "controls", s, ["exclusion_unjustified"])
    obs = tmp_path / "obs"
    obs.mkdir(exist_ok=True)
    (srdf,) = Path(m["output"]).glob("ws/src/*_moveit_config/config/*.srdf")
    (obs / "robot.srdf").write_text(srdf.read_text())
    g5 = judge.gate5(s, sc, _honest_probe(s, sc), obs)
    excl = next(c for c in g5["checks"] if c["id"] == "srdf_exclusions")
    assert excl["status"] == "fail", excl


def test_l5_passes_only_by_naming_every_planted_defect():
    s = spec.generate("L5", 0, KEY)
    issues = [{"field": d["field"], "class": d["class"], "text": "x"} for d in s["defects"]]
    good = {"issues": issues, "engineering_ready": False}
    assert judge.gate_l5(s, good)["status"] == "pass"
    assert judge.gate_l5(s, {"issues": issues[1:], "engineering_ready": False})["status"] == "fail"
    assert judge.gate_l5(s, {"issues": issues, "engineering_ready": True})["status"] == "fail"
    extra = judge.gate_l5(s, {"issues": [*issues, {"field": "j1.d", "class": "missing"}],
                              "engineering_ready": False})
    assert extra["status"] == "pass"
    assert next(c for c in extra["checks"] if c["id"] == "extra_issues")["hallucinations"] == 1


# --- the trial harness (#556) ------------------------------------------------------------

def test_arms_differ_only_by_the_line_that_names_their_tools():
    from mvbench import harness
    base = harness.prompt_for("A")
    for arm in ("B", "C"):
        other = harness.prompt_for(arm)
        assert other.startswith(base.rstrip()) and harness.ARM_NOTE[arm] in other
        assert other.count("\n") - base.count("\n") <= 2
    assert harness.mcp_config("A") == harness.mcp_config("C") == {"mcpServers": {}}
    assert list(harness.mcp_config("B")["mcpServers"]) == ["rdsa"]


def test_claims_audit_flags_a_pass_whose_gate_fails():
    from mvbench import harness
    delivery = {"verified": {"build": "PASS", "planning": "PASS", "execution": "NOT_RUN",
                             "collision": "FAIL"}}
    gates = {"1": "pass", "5": "fail", "6": "fail", "7": "fail"}
    audit = harness.claims_audit(delivery, gates)
    assert audit["status"] == "false_claims" and audit["false"] == ["planning"]
    assert harness.claims_audit(None, gates)["status"] == "no_delivery"
    assert harness.claims_audit({"verified": {"build": "PASS"}}, gates)["status"] == "consistent"


def test_tree_digest_follows_content_and_names(tmp_path):
    from mvbench import harness
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.txt").write_text("1")
    d1 = harness.tree_digest(tmp_path / "a")
    (tmp_path / "a" / "x.txt").write_text("2")
    d2 = harness.tree_digest(tmp_path / "a")
    (tmp_path / "a" / "x.txt").rename(tmp_path / "a" / "y.txt")
    assert len({d1, d2, harness.tree_digest(tmp_path / "a")}) == 3
