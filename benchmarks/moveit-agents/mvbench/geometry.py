"""Rigid transforms, box mass properties, a box-box collision test and mesh writers.

The benchmark's robots are made of boxes, so the evaluator knows their exact geometry, mass
properties and collisions from the specification alone. Nothing here reads a URDF or imports
RDSA or ROS.
"""
from __future__ import annotations

import math
import struct
from collections.abc import Iterable, Sequence

import numpy as np

Matrix = np.ndarray

# Unit name -> metres per file unit.
UNITS = {"m": 1.0, "mm": 0.001, "inch": 0.0254}


def rot_x(a: float) -> Matrix:
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    m[1:3, 1:3] = [[c, -s], [s, c]]
    return m


def rot_y(a: float) -> Matrix:
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


def rot_z(a: float) -> Matrix:
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    m[0:2, 0:2] = [[c, -s], [s, c]]
    return m


def trans(x: float, y: float, z: float) -> Matrix:
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def rpy(r: float, p: float, y: float) -> Matrix:
    """Fixed-axis roll, pitch, yaw as URDF uses them: Rz(y) Ry(p) Rx(r)."""
    return rot_z(y) @ rot_y(p) @ rot_x(r)


def pose(xyz: Sequence[float], rpy_rad: Sequence[float] = (0.0, 0.0, 0.0)) -> Matrix:
    return trans(*xyz) @ rpy(*rpy_rad)


def to_xyz_rpy(m: Matrix) -> tuple[list[float], list[float]]:
    r = m[:3, :3]
    pitch = math.asin(max(-1.0, min(1.0, -r[2, 0])))
    if abs(r[2, 0]) < 1.0 - 1e-12:
        roll = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(r[1, 0], r[0, 0])
    else:  # gimbal lock: put everything in yaw
        roll = 0.0
        yaw = math.atan2(-r[0, 1], r[1, 1])
    return [float(v) for v in m[:3, 3]], [roll, pitch, yaw]


def quat(m: Matrix) -> list[float]:
    """x, y, z, w of a rotation matrix, w >= 0."""
    r = m[:3, :3]
    t = r[0, 0] + r[1, 1] + r[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, s / 4]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [s / 4, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 1] + r[1, 0]) / s, s / 4, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, s / 4, (r[1, 0] - r[0, 1]) / s]
    if q[3] < 0:
        q = [-v for v in q]
    return [float(v) for v in q]


def angle_between(a: Matrix, b: Matrix) -> float:
    """Rotation angle of a^-1 b, radians."""
    r = a[:3, :3].T @ b[:3, :3]
    return math.acos(max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0)))


def rotvec(r: Matrix) -> np.ndarray:
    """Rotation vector (axis times angle) of a rotation matrix, right up to an angle of pi.

    The skew part of r alone vanishes at an angle of pi, so it cannot tell a half turn from
    no turn."""
    r = np.asarray(r, dtype=float)[:3, :3]
    c = max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) / 2.0))
    ang = math.acos(c)
    w = 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    s = math.sin(ang)
    if s > 1e-6:
        return w * (ang / s)
    if c > 0:
        return w
    # a half turn: the axis is the column of (r + I) / 2 with the largest norm
    b = (r + np.eye(3)) / 2.0
    k = int(np.argmax(np.diag(b)))
    axis = b[:, k] / math.sqrt(max(b[k, k], 1e-12))
    return axis / np.linalg.norm(axis) * ang


def dh_standard(a: float, alpha: float, d: float, theta: float) -> Matrix:
    return rot_z(theta) @ trans(0, 0, d) @ trans(a, 0, 0) @ rot_x(alpha)


def dh_modified(a: float, alpha: float, d: float, theta: float) -> Matrix:
    """Craig's convention: a and alpha are those of the previous axis (a_{i-1}, alpha_{i-1})."""
    return rot_x(alpha) @ trans(a, 0, 0) @ rot_z(theta) @ trans(0, 0, d)


# --- boxes -------------------------------------------------------------------------------

class Box:
    """A solid box: size (x, y, z) in metres, pose of its centre in some frame."""

    def __init__(self, size: Sequence[float], pose_: Matrix, name: str = "") -> None:
        self.size = np.array(size, dtype=float)
        self.pose = np.array(pose_, dtype=float)
        self.name = name

    def moved(self, m: Matrix) -> Box:
        return Box(self.size, m @ self.pose, self.name)

    def volume(self) -> float:
        return float(np.prod(self.size))

    def corners(self) -> np.ndarray:
        h = self.size / 2
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        local = signs * h
        return (self.pose[:3, :3] @ local.T).T + self.pose[:3, 3]

    def to_dict(self) -> dict:
        xyz, rpy_ = to_xyz_rpy(self.pose)
        return {"name": self.name, "size_m": [float(v) for v in self.size], "xyz_m": xyz,
                "rpy_rad": rpy_}

    @staticmethod
    def from_dict(d: dict) -> Box:
        return Box(d["size_m"], pose(d["xyz_m"], d["rpy_rad"]), d.get("name", ""))


def box_along(p: Sequence[float], q: Sequence[float], width: float, name: str = "",
              before: float | None = None, after: float | None = None) -> Box:
    """A box of square section `width` from p to q, reaching `before` past p and `after`
    past q (width/2 by default), so that two boxes meeting at a joint overlap there."""
    before = width / 2 if before is None else before
    after = width / 2 if after is None else after
    p, q = np.asarray(p, float), np.asarray(q, float)
    v = q - p
    length = float(np.linalg.norm(v))
    m = np.eye(4)
    z = v / length if length > 1e-9 else np.array([0.0, 0.0, 1.0])
    helper = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m[:3, :3] = np.column_stack([x, y, z])
    m[:3, 3] = p + z * (length + after - before) / 2
    return Box((width, width, length + before + after), m, name)


def mass_properties(boxes: Iterable[Box],
                    density: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass, centre of mass and inertia about the centre of mass, in the boxes' frame. The
    boxes count as separate solids: where two overlap, both count."""
    boxes = list(boxes)
    masses = [density * b.volume() for b in boxes]
    total = sum(masses)
    com = sum(m * b.pose[:3, 3] for m, b in zip(masses, boxes, strict=True)) / total
    inertia = np.zeros((3, 3))
    for m, b in zip(masses, boxes, strict=True):
        x, y, z = b.size
        local = np.diag([m * (y * y + z * z) / 12, m * (x * x + z * z) / 12,
                         m * (x * x + y * y) / 12])
        r = b.pose[:3, :3]
        d = b.pose[:3, 3] - com
        inertia += r @ local @ r.T + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return float(total), com, inertia


def transform_inertia(m: Matrix, com: np.ndarray,
                      inertia: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre of mass and inertia (about it) of a body, moved by m."""
    r = m[:3, :3]
    return r @ com + m[:3, 3], r @ inertia @ r.T


def boxes_overlap(a: Box, b: Box, margin: float = 0.0) -> bool:
    """Separating-axis test of two oriented boxes. margin > 0 grows both boxes."""
    ra, rb = a.pose[:3, :3], b.pose[:3, :3]
    ha, hb = a.size / 2 + margin, b.size / 2 + margin
    t = b.pose[:3, 3] - a.pose[:3, 3]
    if float(t @ t) > (float(np.linalg.norm(ha)) + float(np.linalg.norm(hb))) ** 2:
        return False  # farther apart than the enclosing spheres
    cross = np.cross(ra.T[:, None, :], rb.T[None, :, :]).reshape(9, 3)
    norms = np.linalg.norm(cross, axis=1)
    axes = np.vstack([ra.T, rb.T, cross[norms > 1e-9] / norms[norms > 1e-9, None]])
    pa = np.abs(axes @ ra) @ ha
    pb = np.abs(axes @ rb) @ hb
    return not bool(np.any(np.abs(axes @ t) > pa + pb))


def box_distance_lower_bound(a: Box, b: Box) -> float:
    """The largest separation along any of the 15 SAT axes: 0 if they overlap, otherwise a
    lower bound of their distance (exact for face-separated boxes)."""
    ra, rb = a.pose[:3, :3], b.pose[:3, :3]
    ha, hb = a.size / 2, b.size / 2
    t = b.pose[:3, 3] - a.pose[:3, 3]
    axes = [ra[:, i] for i in range(3)] + [rb[:, i] for i in range(3)]
    for i in range(3):
        for j in range(3):
            c = np.cross(ra[:, i], rb[:, j])
            n = np.linalg.norm(c)
            if n > 1e-9:
                axes.append(c / n)
    best = 0.0
    for axis in axes:
        pa = sum(ha[i] * abs(np.dot(ra[:, i], axis)) for i in range(3))
        pb = sum(hb[i] * abs(np.dot(rb[:, i], axis)) for i in range(3))
        best = max(best, abs(np.dot(t, axis)) - pa - pb)
    return float(best)


# --- meshes --------------------------------------------------------------------------------

_FACES = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]


def triangles(boxes: Iterable[Box]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Outward-facing triangles of each box, in the boxes' frame (metres)."""
    out = []
    for b in boxes:
        c = b.corners()
        centre = b.pose[:3, 3]
        for f in _FACES:
            for tri in ((f[0], f[1], f[2]), (f[0], f[2], f[3])):
                p = [c[i] for i in tri]
                n = np.cross(p[1] - p[0], p[2] - p[0])
                if np.dot(n, p[0] - centre) < 0:
                    p = [p[0], p[2], p[1]]
                out.append((p[0], p[1], p[2]))
    return out


def _r(v: float) -> float:
    # Round to 1e-9 of the file unit so that the bytes do not depend on float noise.
    return round(float(v), 9) + 0.0


def stl(tris, per_unit: float, name: str) -> bytes:
    """Binary STL; coordinates in the file unit (metres / per_unit)."""
    head = f"{name} (benchmark m1, CC0-1.0)".encode()[:80].ljust(80, b" ")
    body = [head, struct.pack("<I", len(tris))]
    for t in tris:
        n = np.cross(t[1] - t[0], t[2] - t[0])
        n = n / (np.linalg.norm(n) or 1.0)
        body.append(struct.pack("<3f", *[_r(v) for v in n]))
        for p in t:
            body.append(struct.pack("<3f", *[_r(v / per_unit) for v in p]))
        body.append(b"\0\0")
    return b"".join(body)


def obj(tris, per_unit: float, name: str) -> bytes:
    lines = [f"# {name} (benchmark m1, CC0-1.0)", f"o {name}"]
    for t in tris:
        for p in t:
            lines.append("v " + " ".join(f"{_r(v / per_unit):.9g}" for v in p))
    for i in range(len(tris)):
        lines.append(f"f {3 * i + 1} {3 * i + 2} {3 * i + 3}")
    return ("\n".join(lines) + "\n").encode()


def dae(tris, per_unit: float, unit_name: str, name: str) -> bytes:
    """COLLADA 1.4.1 that states its unit in <asset><unit>."""
    pos = " ".join(f"{_r(v / per_unit):.9g}" for t in tris for p in t for v in p)
    n = len(tris) * 3
    idx = " ".join(str(i) for i in range(n))
    return f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><contributor><comments>{name} (benchmark m1, CC0-1.0)</comments></contributor>
    <unit name="{unit_name}" meter="{per_unit:g}"/><up_axis>Z_UP</up_axis></asset>
  <library_geometries><geometry id="g" name="{name}"><mesh>
    <source id="p"><float_array id="pa" count="{n * 3}">{pos}</float_array>
      <technique_common><accessor source="#pa" count="{n}" stride="3">
        <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
      </accessor></technique_common></source>
    <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
    <triangles count="{len(tris)}"><input semantic="VERTEX" source="#v" offset="0"/>
      <p>{idx}</p></triangles>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="s"><node id="n" name="{name}">
    <instance_geometry url="#g"/></node></visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#s"/></scene>
</COLLADA>
""".encode()


def mesh_bytes(fmt: str, tris, unit: str, name: str) -> bytes:
    per_unit = UNITS[unit]
    if fmt == "stl":
        return stl(tris, per_unit, name)
    if fmt == "obj":
        return obj(tris, per_unit, name)
    if fmt == "dae":
        names = {"m": "meter", "mm": "millimeter", "inch": "inch"}
        return dae(tris, per_unit, names[unit], name)
    raise ValueError(fmt)
