#!/usr/bin/env python3
"""Cut the generated meshes into true-scale section drawings: doc/sections.png"""
import os
import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ME = lambda n: trimesh.load(os.path.join(PKG, "meshes", n + ".stl"))
props = {}
for line in open(os.path.join(PKG, "urdf", "generated_properties.xacro")):
    if 'xacro:property name="' in line and "value=" in line:
        k = line.split('name="')[1].split('"')[0]
        v = line.split('value="')[1].split('"')[0]
        try:
            props[k] = float(v)
        except ValueError:
            pass
R, PH, XH = props["concave_radius"], props["roll_phi_home"], props["yaw_x_home"]
RL, YL = props["roll_upper"], props["yaw_upper"]


def roll_T(side, q):
    T = trimesh.transformations.rotation_matrix(side * (PH + q), (1, 0, 0))
    T[:3, 3] = (0, 0, R)
    return T


def yaw_T(side, q):
    T = trimesh.transformations.rotation_matrix(0 if side > 0 else np.pi, (0, 0, 1))
    T[:3, 3] = (side * (XH + q), 0, 0)
    return T


def placed(mesh, T):
    m = mesh.copy(); m.apply_transform(T); return m


def section_lines(mesh, origin, normal, axes):
    s = mesh.section(plane_origin=origin, plane_normal=normal)
    if s is None:
        return []
    out = []
    for ent in s.entities:
        P = s.vertices[ent.points]
        out.append(np.c_[P[:, axes[0]], P[:, axes[1]]] * 1000)
    return out


def draw(ax, mesh, origin, normal, axes, color, lw=1.0, fill=None, alpha=1.0):
    for L in section_lines(mesh, origin, normal, axes):
        if fill is not None:
            ax.fill(L[:, 0], L[:, 1], color=fill, alpha=alpha, lw=0)
        ax.plot(L[:, 0], L[:, 1], color=color, lw=lw)


shell, rails, ropes, pulleys = ME("deck_shell"), ME("rails"), ME("ropes"), ME("pulleys")
rw, yw, imu = ME("roll_weight"), ME("yaw_weight"), ME("imu")
base, hanger, wheel = ME("baseplate"), ME("hanger"), ME("wheel")
motor, battery = ME("motor"), ME("battery")
TX, AD = props["truck_x"], props["axle_drop"]

fig = plt.figure(figsize=(14, 12))
gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.15])

# A: cross-section through the roll channel (x = 0)
ax = fig.add_subplot(gs[0, :])
draw(ax, shell, (0.0, 0, 0), (1, 0, 0), (1, 2), "#5a4632", 1.0, fill="#c8a47e", alpha=0.6)
for q, a in ((-RL, 0.25), (RL, 0.25), (0.0, 1.0)):
    for side in (1, -1):
        draw(ax, placed(rw, roll_T(side, q)), (0.0, 0, 0), (1, 0, 0), (1, 2), "#b01818", 0.8,
             fill="#e03030", alpha=a)
draw(ax, placed(imu, trimesh.transformations.translation_matrix((0, 0, props["imu_z"]))), (0.0, 0, 0), (1, 0, 0), (1, 2), "#a08000", 0.8, fill="#ffd400")
ax.set_title("Section at the deck centre (x = 0): roll weights at home (solid) and fully in / out (faint), IMU in the middle",
             loc="left", fontsize=11, fontweight="bold")
ax.annotate("concave R = 476.5 mm", (-80, 7.5), (-60, 22), fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.7))
ax.annotate("hollow channel between 1.5 mm top skin\nand 1.0 mm bottom skin (8.5 mm tall)", (60, 1), (35, -22), fontsize=9,
            arrowprops=dict(arrowstyle="->", lw=0.7))
ax.set_aspect("equal"); ax.set_xlim(-110, 110); ax.set_ylim(-30, 30); ax.set_xlabel("y (mm)"); ax.set_ylabel("z (mm)")
ax.grid(color="#eeeeee", lw=0.5)

# B: cross-section through the yaw channel and the front yaw weight (x = 133.5 mm)
ax = fig.add_subplot(gs[1, 0])
draw(ax, shell, (XH, 0, 0), (1, 0, 0), (1, 2), "#5a4632", 1.0, fill="#c8a47e", alpha=0.6)
draw(ax, rails, (XH, 0, 0), (1, 0, 0), (1, 2), "#333333", 0.8, fill="#777777")
draw(ax, ropes, (XH, 0, 0), (1, 0, 0), (1, 2), "#ff8c00", 0.8, fill="#ff8c00")
draw(ax, placed(yw, yaw_T(1, 0)), (XH, 0, 0), (1, 0, 0), (1, 2), "#1e3a9a", 0.8, fill="#3355ee")
ax.set_title("Section at x = 133.5 mm: yaw weight on its two rails,\nboth rope strands underneath", loc="left", fontsize=11, fontweight="bold")
ax.set_aspect("equal"); ax.set_xlim(-40, 40); ax.set_ylim(-14, 14); ax.set_xlabel("y (mm)"); ax.set_ylabel("z (mm)")
ax.grid(color="#eeeeee", lw=0.5)

# C: section through the front truck (x = 204.8 mm)
ax = fig.add_subplot(gs[1, 1])
Tt = trimesh.transformations.translation_matrix((TX, 0, -props["deck_half_thickness"]))
for mesh, ec, fc in ((shell, "#5a4632", "#c8a47e"), (placed(base, Tt), "#555555", "#c9ced6"), (placed(hanger, Tt), "#555555", "#dfe3ea")):
    draw(ax, mesh, (TX - 0.012, 0, 0), (1, 0, 0), (1, 2), ec, 0.8, fill=fc, alpha=0.8)
for sy in (1, -1):
    Tw = trimesh.transformations.translation_matrix((TX, sy * props["wheel_y"], -props["deck_half_thickness"] - AD))
    draw(ax, placed(wheel, Tw), (TX, 0, 0), (1, 0, 0), (1, 2), "#8a8470", 0.8, fill="#f2eedc")
draw(ax, placed(motor, Tt), (TX - 0.0468, 0, 0), (1, 0, 0), (1, 2), "#222222", 0.8, fill="#444448")
ax.set_title("Front truck, cut through the kingpin boss + pod (x = 193 mm)\nand the axle (x = 204.8 mm, wheels)", loc="left", fontsize=11, fontweight="bold")
ax.set_aspect("equal"); ax.set_xlim(-115, 115); ax.set_ylim(-95, 20); ax.set_xlabel("y (mm)"); ax.set_ylabel("z (mm)")
ax.grid(color="#eeeeee", lw=0.5)

# D: longitudinal section along the centreline (y = 0)
ax = fig.add_subplot(gs[2, :])
draw(ax, shell, (0, 0.0, 0), (0, 1, 0), (0, 2), "#5a4632", 1.0, fill="#c8a47e", alpha=0.6)
for side in (1, -1):
    for q, a in ((-YL, 0.25), (YL, 0.25), (0.0, 1.0)):
        draw(ax, placed(yw, yaw_T(side, q)), (0, 0.0, 0), (0, 1, 0), (0, 2), "#1e3a9a", 0.6, fill="#3355ee", alpha=a)
    Ts = trimesh.transformations.rotation_matrix(0 if side > 0 else np.pi, (0, 0, 1))
    Ts[:3, 3] = (side * TX, 0, -props["deck_half_thickness"])
    draw(ax, placed(base, Ts), (0, 0.0, 0), (0, 1, 0), (0, 2), "#555555", 0.7, fill="#c9ced6", alpha=0.8)
    draw(ax, placed(hanger, Ts), (0, 0.0, 0), (0, 1, 0), (0, 2), "#555555", 0.7, fill="#dfe3ea", alpha=0.8)
    Tw = trimesh.transformations.translation_matrix((side * TX, 0.0827, -props["deck_half_thickness"] - AD))
    draw(ax, placed(wheel, Tw), (0, 0.0827, 0), (0, 1, 0), (0, 2), "#8a8470", 0.6, fill="#f2eedc", alpha=0.6)
draw(ax, placed(imu, trimesh.transformations.translation_matrix((0, 0, props["imu_z"]))), (0, 0.0, 0), (0, 1, 0), (0, 2), "#a08000", 0.8, fill="#ffd400")
ax.set_title("Centreline section (y = 0): 20° kicks on a 70 mm radius, yaw channel between the bolts, yaw weights home / in / out, trucks (wheels behind)",
             loc="left", fontsize=11, fontweight="bold")
ax.set_aspect("equal"); ax.set_xlim(-420, 420); ax.set_ylim(-95, 60); ax.set_xlabel("x (mm)"); ax.set_ylabel("z (mm)")
ax.grid(color="#eeeeee", lw=0.5)

fig.tight_layout()
out = os.path.join(PKG, "doc", "sections.png")
fig.savefig(out, dpi=110)
print("wrote", out)
