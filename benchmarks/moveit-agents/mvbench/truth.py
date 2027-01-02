"""Ground truth of a case instance, computed from its specification only.

Forward kinematics is the DH product of the specification with the mount, flange, gripper and
TCP transforms; bodies are the specification's boxes. No URDF, RDSA, xacro or ROS is read, so
a mistake in any of them cannot also be in the truth.

Joint values are in the datasheet's sense (radians, metres): a joint whose direction is -1
turns the DH theta the other way.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from . import geometry as g

D = math.radians
UR_JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint",
             "wrist_2_joint", "wrist_3_joint")
UR_ALPHA = (math.pi / 2, 0, 0, math.pi / 2, -math.pi / 2, 0)
# Pairs of bodies that touch by construction and that a configuration must exclude.
ADJACENT_EXTRA = (("pedestal", "base_link"), ("carriage", "pedestal"), ("rail", "carriage"),
                  ("link_6", "adapter"), ("adapter", "palm"), ("link_6", "palm"),
                  ("palm", "finger_left"), ("palm", "finger_right"))


def _m(f: Mapping[str, Any]) -> np.ndarray:
    return g.pose(f["xyz_m"], [D(v) for v in f["rpy_deg"]])


class Truth:
    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        self.l1 = spec["level"] == "L1"

    # --- joints ---------------------------------------------------------------------------

    def arm_joints(self) -> list[str]:
        if self.l1:
            return list(UR_JOINTS)
        return [j["name"] for j in self.spec["arm"]["joints"]]

    def joints(self) -> list[str]:
        """Every moving joint of the robot, in datasheet names: rail, arm, left jaw."""
        out = []
        if self.spec.get("mount", {}).get("rail"):
            out.append("rail")
        out += self.arm_joints()
        out.append("finger_left_joint" if not self.l1 else "finger_joint")
        return out

    def limits(self) -> dict[str, dict[str, float]]:
        """Position, velocity, acceleration, effort of each joint, in SI units."""
        if self.l1:
            acc = D(self.spec["arm_limits"]["acceleration_deg_s2"])
            return {j: {"acceleration": acc} for j in UR_JOINTS}
        out = {}
        for j in self.spec["arm"]["joints"]:
            out[j["name"]] = {"lower": D(j["lower_deg"]), "upper": D(j["upper_deg"]),
                              "velocity": D(j["velocity_deg_s"]),
                              "acceleration": D(j["acceleration_deg_s2"]),
                              "effort": j["effort_nm"]}
        gr = self.spec["gripper"]
        out["finger_left_joint"] = {"lower": 0.0, "upper": gr["stroke_per_jaw_m"],
                                    "velocity": gr["velocity_m_s"],
                                    "acceleration": gr["acceleration_m_s2"],
                                    "effort": gr["effort_n"]}
        rail = self.spec["mount"]["rail"]
        if rail:
            out["rail"] = {"lower": 0.0, "upper": rail["length_m"],
                           "velocity": rail["velocity_m_s"],
                           "acceleration": rail["acceleration_m_s2"], "effort": rail["effort_n"]}
        return out

    def home(self) -> dict[str, float]:
        if self.l1:
            return {k: D(v) for k, v in self.spec["home_deg"].items()}
        out = {k: D(v) for k, v in self.spec["home_deg"].items()}
        out["finger_left_joint"] = self.spec["gripper_home_m"]
        if self.spec["mount"]["rail"]:
            out["rail"] = self.spec["rail_home_m"]
        return out

    # --- frames ---------------------------------------------------------------------------

    def mount_frame(self, q: Mapping[str, float]) -> np.ndarray:
        """World pose of the pedestal's foot (on the carriage with a rail)."""
        m = self.spec["mount"]
        foot = g.trans(*m["pedestal_xyz_m"])
        if m.get("rail"):
            r = m["rail"]
            foot = g.trans(q.get("rail", self.spec.get("rail_home_m", 0.0)), 0,
                           r["rail_size_m"][2] + r["carriage_size_m"][2]) @ foot
        return foot

    def carriage_frame(self, q: Mapping[str, float]) -> np.ndarray:
        r = self.spec["mount"]["rail"]
        return g.trans(q.get("rail", self.spec.get("rail_home_m", 0.0)), 0, r["rail_size_m"][2])

    def base_frame(self, q: Mapping[str, float]) -> np.ndarray:
        """World pose of base_link: DH frame 0 (for L1, UR's base_link)."""
        m = self.spec["mount"]
        return self.mount_frame(q) @ g.trans(0, 0, m["pedestal_size_m"][2]) @ \
            g.rot_z(D(m["base_yaw_deg"]))

    def mount_top(self) -> list[float]:
        return [float(v) for v in self.base_frame({})[:3, 3]]

    def arm_frames(self, q: Mapping[str, float]) -> dict[str, np.ndarray]:
        """World frames dh_0 .. dh_6 and flange of the arm."""
        out: dict[str, np.ndarray] = {}
        if self.l1:
            base = self.base_frame(q)
            out["base_link"] = base
            chain = base @ g.rot_z(math.pi)
            out["dh_0"] = chain
            ur = self.spec["vendor"]["arm"]["dh_published"]
            d = (ur["d1"], 0, 0, ur["d4"], ur["d5"], ur["d6"])
            a = (0, ur["a2"], ur["a3"], 0, 0, 0)
            for i, name in enumerate(UR_JOINTS):
                chain = chain @ g.dh_standard(a[i], UR_ALPHA[i], d[i], q.get(name, 0.0))
                out[f"dh_{i + 1}"] = chain
            out["flange"] = chain  # tool0
            return out
        arm = self.spec["arm"]
        dh = g.dh_standard if arm["convention"] == "standard" else g.dh_modified
        chain = self.base_frame(q)
        out["dh_0"] = chain
        for i, j in enumerate(arm["joints"]):
            theta = D(j["theta_offset_deg"]) + j["direction"] * q.get(j["name"], 0.0)
            chain = chain @ dh(j["a_m"], D(j["alpha_deg"]), j["d_m"], theta)
            out[f"dh_{i + 1}"] = chain
        out["flange"] = chain @ _m(arm["flange"])
        return out

    def link_frames(self, q: Mapping[str, float]) -> dict[str, np.ndarray]:
        """World pose of every body's own frame (the frame its boxes are given in), and the
        named frames base_link, flange, tcp, pad_left, pad_right."""
        if self.l1:
            arm = self.arm_frames(q)
            return {"base_link": arm["base_link"], "flange": arm["flange"],
                    "tcp": arm["flange"] @ g.trans(0, 0, self.spec["vendor"]["gripper"]
                                                  ["tcp_from_tool0_m"])}
        arm = self.arm_frames(q)
        out = {"base_link": arm["dh_0"], "flange": arm["flange"]}
        for i in range(1, 7):
            out[f"link_{i}"] = arm[f"dh_{i}"]
        mount = self.spec["mount"]
        out["pedestal"] = self.mount_frame(q)
        if mount["rail"]:
            out["rail"] = np.eye(4)
            out["carriage"] = self.carriage_frame(q)
        gr = self.spec["gripper"]
        palm = arm["flange"]
        if gr["adapter"]:
            out["adapter"] = arm["flange"] @ g.trans(0, 0, gr["adapter"]["size_m"][2])
            palm = arm["flange"] @ _m(gr["adapter"]["mount"]) @ \
                g.trans(0, 0, gr["adapter"]["size_m"][2])
        out["palm"] = palm
        pz = gr["palm_size_m"][2]
        opening = q.get("finger_left_joint", self.spec.get("gripper_home_m", 0.0))
        half = gr["closed_gap_m"] / 2 + opening
        out["finger_left"] = palm @ g.trans(0, half, pz)
        out["finger_right"] = palm @ g.trans(0, -half, pz)
        tip = gr["finger_size_m"][2] - gr["pad_inset_m"]
        out["pad_left"] = out["finger_left"] @ g.trans(0, 0, tip)
        out["pad_right"] = out["finger_right"] @ g.trans(0, 0, tip)
        out["tcp"] = palm @ g.trans(0, 0, pz + tip)
        return out

    def tcp_in_flange(self) -> np.ndarray:
        f = self.link_frames(self.home())
        return np.linalg.inv(f["flange"]) @ f["tcp"]

    # --- bodies ---------------------------------------------------------------------------

    def boxes(self, q: Mapping[str, float]) -> list[tuple[str, g.Box]]:
        """Every box of the robot in world, with its link."""
        frames = self.link_frames(q)
        out = []
        for link, body in self.spec.get("bodies", {}).items():
            for b in body["boxes"]:
                out.append((link, g.Box.from_dict(b).moved(frames[link])))
        return out

    def adjacent(self) -> set[frozenset[str]]:
        links = list(self.spec.get("bodies", {}))
        chain = ["base_link"] + [f"link_{i}" for i in range(1, 7)]
        pairs = {frozenset(p) for p in zip(chain, chain[1:], strict=False)}
        pairs |= {frozenset(p) for p in ADJACENT_EXTRA if set(p) <= set(links)}
        return pairs

    def colliding_pairs(self, q: Mapping[str, float]) -> set[frozenset[str]]:
        """Pairs of different links whose boxes overlap at q (adjacent pairs included)."""
        boxes = self.boxes(q)
        out = set()
        for i, (la, a) in enumerate(boxes):
            for lb, b in boxes[i + 1:]:
                if la != lb and frozenset((la, lb)) not in out and g.boxes_overlap(a, b):
                    out.add(frozenset((la, lb)))
        return out

    def ik(self, target: np.ndarray, seed: int = 0, tries: int = 40,
           ok=None) -> dict[str, float] | None:
        """Joints of the arm (and rail) that put the TCP at target, inside the limits, by
        damped least squares from random starts; ok(q) may reject a solution (collisions)."""
        names = [j for j in self.joints() if j not in ("finger_left_joint", "finger_joint")]
        lim = self.limits()
        lo = np.array([lim[j]["lower"] for j in names])
        hi = np.array([lim[j]["upper"] for j in names])
        rng = np.random.default_rng(seed)
        base = self.home()

        def err(x: np.ndarray) -> np.ndarray:
            m = self.link_frames({**base, **dict(zip(names, x, strict=True))})["tcp"]
            dp = target[:3, 3] - m[:3, 3]
            # the full rotation vector: the skew part alone is zero at a half turn too, which
            # let upside-down grasps count as solved
            ang = g.rotvec(target[:3, :3] @ m[:3, :3].T)
            return np.concatenate([dp, ang])

        for k in range(tries):
            x = np.array([base[j] for j in names]) if k == 0 else rng.uniform(lo, hi)
            for _ in range(150):
                e = err(x)
                if np.linalg.norm(e[:3]) < 1e-5 and np.linalg.norm(e[3:]) < 1e-4:
                    break
                jac = np.empty((6, len(names)))
                for i in range(len(names)):
                    d = np.zeros(len(names))
                    d[i] = 1e-6
                    jac[:, i] = (err(x + d) - e) / -1e-6
                step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), e)
                x = np.clip(x + step, lo, hi)
            else:
                continue
            q = {**base, **dict(zip(names, (float(v) for v in x), strict=True))}
            if ok is None or ok(q):
                return q
        return None

    def sanity(self) -> list[str]:
        """Why a generated candidate cannot be used, or nothing."""
        if self.l1:
            return []
        problems = []
        home = self.home()
        for name, lim in self.limits().items():
            v = home.get(name)
            if v is not None and not lim["lower"] - 1e-9 <= v <= lim["upper"] + 1e-9:
                problems.append(f"home {name} out of limits")
        bad = self.colliding_pairs(home) - self.adjacent()
        if bad:
            problems.append("home in collision: " + ", ".join(sorted("|".join(sorted(p))
                                                                     for p in bad)))
        world = [g.Box(o["size_m"], g.pose(o["xyz_m"], [D(v) for v in o["rpy_deg"]]), o["name"])
                 for o in self.spec.get("workcell", {}).get("obstacles", [])]
        hits = sorted({f"{link}|{o.name}" for link, b in self.boxes(home) for o in world
                       if g.boxes_overlap(b, o)})
        if hits:
            problems.append("home touches the workcell: " + ", ".join(hits))
        tcp = self.link_frames(home)["tcp"][:3, 3]
        base = self.base_frame(home)[:3, 3]
        if tcp[2] < base[2] - 0.2:
            problems.append("home TCP below the base")
        return problems
