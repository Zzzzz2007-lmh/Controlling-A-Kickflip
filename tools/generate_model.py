#!/usr/bin/env python3
"""Generate the skateboard meshes and mass properties for skateboard_sim.

Outputs (relative to the package root):
  meshes/*.stl                         visual meshes (metres)
  urdf/generated_properties.xacro      masses, centres of mass, inertia tensors, key dimensions

Run from anywhere:  python3 tools/generate_model.py
Needs: numpy, trimesh, manifold3d, shapely, ezdxf  (pip install ...)

Frames (all right-handed, metres):
  deck      origin at the deck centre on the mid-surface; x = toward the nose, y = left, z = up
  truck     origin at the bolt-pattern centre on the deck underside; x = outboard (toward that truck's
            end of the board), so the rear truck is the same part rotated 180 deg about z
  wheel     origin at the wheel centre, spin axis = y
  roll weight  origin on the concave's centre of curvature (R above the deck centre); the weight sits
            R below it, so the joint is a revolute about x and the weight slides along the concave arc
  yaw weight   origin at the weight centre on the mid-surface; slides along x

Sources for dimensions: see claude/skateboard-dimensions-reference.md in the project.
Values marked ESTIMATE are not published and should be replaced by measurements of a real truck.
"""
import os
import sys
import numpy as np
import trimesh
from trimesh.creation import box as tbox, cylinder as tcyl
import shapely.geometry as sg
import ezdxf

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MESH_DIR = os.path.join(PKG, "meshes")
URDF_DIR = os.path.join(PKG, "urdf")
DXF = os.path.join(PKG, "tools", "8_14_6-625_6-625.dxf")
os.makedirs(MESH_DIR, exist_ok=True)

# ----------------------------------------------------------------------------- dimensions
IN = 0.0254
T_DECK = 0.011            # deck thickness (7-ply equivalent)
SKIN_TOP, SKIN_BOT = 0.0015, 0.0010
R_CONC = 0.4765           # concave radius of the mid-surface (measured from the open-source mold)
CONC_FULL, CONC_ZERO = 0.180, 0.255   # concave constant to |x|=180 mm, faded out by 255 mm
KICK_START, KICK_R, KICK_ANG = 0.255, 0.070, np.radians(20.0)
HALF_LEN = 15.75 * IN     # 400.05 mm (8.0" x 31.5" popsicle, 14" wheelbase, 6 5/8" nose and tail)
WB_INNER = 14.0 * IN / 2  # inner bolt holes at +-177.8 mm
HOLE_DX, HOLE_DY = 2.125 * IN, 1.625 * IN     # new-school bolt pattern 54.0 x 41.3 mm
TRUCK_X = WB_INNER + HOLE_DX / 2              # bolt-pattern centre, 204.8 mm
HOLE_D = 0.1875 * IN

# truck (Independent 139 class; custom hollow version with motor + battery pod)
AXLE_DROP = 0.055         # baseplate mounting face -> axle centre (standard height)
AXLE_HALF = 8.0 * IN / 2  # 101.6 mm, axle tip to axle tip 203.2 mm
HANGER_HALF = 0.0695      # 139 mm hanger
PIVOT_ANG = np.radians(50.0)   # ESTIMATE: pivot / kingpin axis angle from the deck plane
WHEEL_R, WHEEL_W, PATCH = 0.026, 0.032, 0.0155   # 52 x 32 mm wheel, 15.5 mm contact patch
WHEEL_Y = HANGER_HALF + 0.0012 + 0.012          # wheel centre = centre of the 24 mm bearing stack

# moving weights (cross layout, 50/50 split of 0.90 kg)
W_EACH = 0.225             # 225 g tungsten per block (was 112.5 g); blocks 6.0 mm thick to fit the 8.5 mm core with the 2 mm rails
ROLL_Y_IN, ROLL_Y_OUT = 0.022, 0.081     # roll-weight centre travel (sideways, along the concave); outer edge stays at 97 mm
YAW_X_IN, YAW_X_OUT = 0.071, 0.196       # yaw-weight centre travel (lengthwise, centreline); clears the roll blocks, outer edge 236.5 mm
ROLL_L, ROLL_W = 0.060, 0.0324           # roll weight: 60 mm along x, 32.4 mm along the arc (6.0 mm thick)
YAW_L, YAW_W = 0.081, 0.024              # yaw weight: 81 mm long, 24 mm wide (fits between the bolts), 6.0 mm thick
TUNGSTEN = 19300.0
DRIVE_X, DRIVE_Y = 0.158, 0.022          # drive pulleys (front: roll loop at y=-0.022, rear: yaw loop at y=+0.022)

# masses (kg) -- total 2.750
M = dict(shell=0.660, rails=0.040, rope=0.025, inserts=0.020, imu=0.005,
         baseplate=0.075, kingpin=0.020, bolts=0.020, motor=0.045, battery=0.020, driver=0.015, drive=0.010,
         hanger=0.150, bushings=0.015,
         urethane=0.065, bearings=0.024, spacer=0.001,
         weight=W_EACH)


# ----------------------------------------------------------------------------- helpers
def cyl_between(p0, p1, r, sections=32):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    v = p1 - p0
    L = np.linalg.norm(v)
    c = tcyl(radius=r, height=L, sections=sections)
    z = np.array([0, 0, 1.0])
    a = v / L
    T = trimesh.geometry.align_vectors(z, a)
    T[:3, 3] = (p0 + p1) / 2
    c.apply_transform(T)
    return c


def box_at(center, size):
    b = tbox(extents=size)
    b.apply_translation(center)
    return b


def hull(*meshes_or_pts):
    pts = []
    for m in meshes_or_pts:
        pts.append(m.vertices if isinstance(m, trimesh.Trimesh) else np.asarray(m))
    return trimesh.convex.convex_hull(np.vstack(pts))


def union(meshes):
    return trimesh.boolean.union(meshes, engine="manifold")


def diff(a, bs):
    return trimesh.boolean.difference([a] + list(bs), engine="manifold")


def ring(center, axis, r_out, r_in, length, sections=48):
    o = cyl_between(np.asarray(center) - np.asarray(axis) * length / 2, np.asarray(center) + np.asarray(axis) * length / 2, r_out, sections)
    i = cyl_between(np.asarray(center) - np.asarray(axis) * (length / 2 + 1e-3), np.asarray(center) + np.asarray(axis) * (length / 2 + 1e-3), r_in, sections)
    return diff(o, [i])


def check(m, name):
    if not m.is_volume:
        trimesh.repair.fix_normals(m)
    if not m.is_volume:
        raise RuntimeError(f"{name}: mesh is not a closed volume")
    return m


# ----------------------------------------------------------------------------- deck surface
def outline_halfwidth():
    """Half-width of the deck outline vs distance from centre (from the open-source DXF)."""
    d = ezdxf.readfile(DXF)
    msp = d.modelspace()
    X0, Y0 = 362.275, 180.29
    pts = []
    for e in msp:
        if e.dxftype() == "SPLINE":
            pts += [((p.x - X0) * IN, (p.y - Y0) * IN) for p in e.flattening(0.0002, segments=400)]
    P = np.array(pts)
    U = P[(P[:, 0] > 9.0 * IN) & (P[:, 1] >= 0)]
    U = U[np.argsort(U[:, 0])]
    s_tab = np.concatenate([[0.0, 9.125 * IN], U[:, 0]])
    w_tab = np.concatenate([[4.0 * IN, 4.0 * IN], U[:, 1]])
    order = np.argsort(s_tab)
    s_tab, w_tab = s_tab[order], w_tab[order]
    s_tab, idx = np.unique(s_tab, return_index=True)
    w_tab = w_tab[idx]
    w_tab[-1] = max(w_tab[-1], 0.0008)
    return lambda s: np.interp(np.abs(s), s_tab, w_tab)


HW = outline_halfwidth()


def centreline(s):
    """Point and tangent angle of the deck centreline at arc length s (kick: 70 mm radius into 20 deg)."""
    a = np.abs(s)
    sg_ = np.sign(s) if np.ndim(s) == 0 else np.sign(s)
    x = np.where(a <= KICK_START, a, 0.0)
    z = np.zeros_like(a)
    phi = np.zeros_like(a)
    s1 = KICK_START + KICK_R * KICK_ANG
    arc = (a > KICK_START) & (a <= s1)
    p = (a - KICK_START) / KICK_R
    x = np.where(arc, KICK_START + KICK_R * np.sin(p), x)
    z = np.where(arc, KICK_R * (1 - np.cos(p)), z)
    phi = np.where(arc, p, phi)
    st = a > s1
    x1, z1 = KICK_START + KICK_R * np.sin(KICK_ANG), KICK_R * (1 - np.cos(KICK_ANG))
    x = np.where(st, x1 + (a - s1) * np.cos(KICK_ANG), x)
    z = np.where(st, z1 + (a - s1) * np.sin(KICK_ANG), z)
    phi = np.where(st, KICK_ANG, phi)
    return sg_ * x, z, sg_ * phi


def concave_fade(s):
    u = np.clip((np.abs(s) - CONC_FULL) / (CONC_ZERO - CONC_FULL), 0, 1)
    return 1 - (3 * u ** 2 - 2 * u ** 3)


def mid_surface(s, y):
    """Mid-surface point for arc-length s along the board and lateral y."""
    x, z, phi = centreline(s)
    zc = concave_fade(s) * (R_CONC - np.sqrt(R_CONC ** 2 - y ** 2))
    # concave offset is applied along the local centreline normal (-sin phi, cos phi)
    return np.stack([x - zc * np.sin(phi), y + 0 * x, z + zc * np.cos(phi)], axis=-1)


def surface_normal(s, y, h=1e-5):
    ds = mid_surface(s + h, y) - mid_surface(s - h, y)
    dy = mid_surface(s, y + h) - mid_surface(s, y - h)
    n = np.cross(ds, dy)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def offset_point(s, y, off):
    return mid_surface(s, y) + off * surface_normal(s, y)


def closed_grid_solid(S, Y, off_top, off_bot):
    """Watertight solid between two offset surfaces over a structured (s, y) grid."""
    ns, nv = S.shape
    top = offset_point(S, Y, off_top).reshape(-1, 3)
    bot = offset_point(S, Y, off_bot).reshape(-1, 3)
    V = np.vstack([top, bot])
    idx = lambda i, j, layer: layer * ns * nv + i * nv + j
    F = []
    for i in range(ns - 1):
        for j in range(nv - 1):
            a, b, c, d = idx(i, j, 0), idx(i + 1, j, 0), idx(i + 1, j + 1, 0), idx(i, j + 1, 0)
            F += [[a, b, c], [a, c, d]]
            a, b, c, d = idx(i, j, 1), idx(i + 1, j, 1), idx(i + 1, j + 1, 1), idx(i, j + 1, 1)
            F += [[a, c, b], [a, d, c]]
    for i in range(ns - 1):            # side walls
        for j in (0, nv - 1):
            a, b, c, d = idx(i, j, 0), idx(i + 1, j, 0), idx(i + 1, j, 1), idx(i, j, 1)
            F += ([[a, d, c], [a, c, b]] if j == 0 else [[a, b, c], [a, c, d]])
    for i in (0, ns - 1):              # end walls
        for j in range(nv - 1):
            a, b, c, d = idx(i, j, 0), idx(i, j + 1, 0), idx(i, j + 1, 1), idx(i, j, 1)
            F += ([[a, b, c], [a, c, d]] if i == 0 else [[a, d, c], [a, c, b]])
    m = trimesh.Trimesh(V, np.array(F), process=True)
    trimesh.repair.fix_normals(m)
    return check(m, "grid solid")


def deck_solid():
    core = np.linspace(-0.23, 0.23, 93)
    u = np.linspace(0, 1, 70)[1:]
    tip = 0.23 + (HALF_LEN - 0.23) * np.sin(np.pi / 2 * u)
    s = np.concatenate([-tip[::-1], core, tip])
    v = np.linspace(-1, 1, 41)
    S = s[:, None] * np.ones_like(v)[None, :]
    Y = HW(S) * v[None, :]
    return closed_grid_solid(S, Y, T_DECK / 2, -T_DECK / 2)


def cavity(x0, x1, y0, y1, ns=None, nv=None):
    """Hollow space between the skins over a rectangle (follows concave and kicks)."""
    ns = ns or max(4, int((x1 - x0) / 0.004) + 2)
    nv = nv or max(4, int((y1 - y0) / 0.004) + 2)
    s = np.linspace(x0, x1, ns)
    yv = np.linspace(y0, y1, nv)
    S, Y = np.meshgrid(s, yv, indexing="ij")
    return closed_grid_solid(S, Y, T_DECK / 2 - SKIN_TOP, -(T_DECK / 2 - SKIN_BOT))


def cavities():
    c = [
        cavity(-0.034, 0.034, -0.097, 0.097),            # roll channel (crosses the board at the centre)
        cavity(-0.247, 0.247, -0.0135, 0.0135),          # yaw channel (centreline, between the bolts)
        cavity(-DRIVE_X - 0.012, -DRIVE_X + 0.012, 0.0, 0.032),   # rear drive-pulley pocket (yaw loop)
        cavity(DRIVE_X - 0.012, DRIVE_X + 0.012, -0.034, -0.016), # front drive-pulley pocket (roll loop)
        cavity(DRIVE_X - 0.008, DRIVE_X + 0.008, -0.095, -0.016), # roll-loop conduit to the edge
        cavity(0.030, DRIVE_X + 0.008, -0.095, -0.083),           # roll-loop conduit along the edge
    ]
    return c


def bolt_points():
    pts = []
    for sx in (1, -1):
        for hx in (WB_INNER, WB_INNER + HOLE_DX):
            for hy in (HOLE_DY / 2, -HOLE_DY / 2):
                pts.append((sx * hx, hy))
    return pts


def build_deck():
    solid = deck_solid()
    holes = [cyl_between((x, y, -0.03), (x, y, 0.03), HOLE_D / 2, 24) for x, y in bolt_points()]
    shell = diff(solid, cavities() + holes)
    return check(shell, "deck shell")


# ----------------------------------------------------------------------------- rails, ropes, pulleys (deck link)
def arc_bar(x0, half_x, phi0, phi1, r_in, r_out, cz=R_CONC, n=48):
    """Bar bent around the x-axis line (y=0, z=cz): rectangle section, swept over angle phi0..phi1."""
    phis = np.linspace(phi0, phi1, n)
    V = []
    for p in phis:
        for (dx, r) in ((-half_x, r_in), (half_x, r_in), (half_x, r_out), (-half_x, r_out)):
            V.append((x0 + dx, r * np.sin(p), cz - r * np.cos(p)))
    V = np.array(V)
    F = []
    for i in range(n - 1):
        for k in range(4):
            a, b = 4 * i + k, 4 * i + (k + 1) % 4
            c, d = 4 * (i + 1) + (k + 1) % 4, 4 * (i + 1) + k
            F += [[a, b, c], [a, c, d]]
    F += [[0, 2, 1], [0, 3, 2]]
    e = 4 * (n - 1)
    F += [[e, e + 1, e + 2], [e, e + 2, e + 3]]
    m = trimesh.Trimesh(V, np.array(F), process=True)
    trimesh.repair.fix_normals(m)
    return check(m, "arc bar")


def deck_z(x, y):
    return float(mid_surface(np.array(x), np.array(y))[2])


def rope_polyline(pts2d, depth=-0.0035, r=0.0004):
    """Rope as a chain of thin cylinders, sitting `depth` below the mid-surface (flat part of the deck)."""
    P = [(x, y, deck_z(x, y) + depth) for x, y in pts2d]
    segs = [cyl_between(P[i], P[i + 1], r, 8) for i in range(len(P) - 1) if np.linalg.norm(np.subtract(P[i], P[i + 1])) > 1e-6]
    return trimesh.util.concatenate(segs)


def arc_rope(x, y0, y1, n=40):
    ys = np.linspace(y0, y1, n)
    return rope_polyline([(x, y) for y in ys])


def pulley(x, y, d, h=0.002, depth=-0.0035):
    z = deck_z(x, y) + depth
    return cyl_between((x, y, z - h / 2), (x, y, z + h / 2), d / 2, 24)


def build_rails():
    rails = []
    r_top = R_CONC + 0.00242              # rail top = underside of the 4.84 mm roll weight
    phi = np.arcsin(0.096 / R_CONC)
    for x0 in (-0.026, 0.026):            # roll rails: continuous arcs across the board
        rails.append(arc_bar(x0, 0.0015, -phi, phi, r_top, r_top + 0.002))
    for sx in (1, -1):                    # yaw rails: straight, centreline channel
        for y0 in (-0.0105, 0.0105):
            rails.append(box_at((sx * 0.1325, y0, -0.00243 - 0.001), (0.209, 0.002, 0.002)))
    return trimesh.util.concatenate(rails)


def build_ropes():
    ropes = []
    # yaw loop (driven by the rear motor): strand C at y=+6 mm carries the FRONT yaw weight,
    # strand D at y=-6 mm carries the REAR yaw weight -> they always move in mirror.
    dx = -DRIVE_X
    ropes.append(rope_polyline([(-0.243, 0.006), (dx - 0.010, 0.006), (dx - 0.0075, 0.017), (dx - 0.005, 0.0255),
                                (dx, 0.0275), (dx + 0.005, 0.0255), (dx + 0.0075, 0.017), (dx + 0.010, 0.006), (0.243, 0.006)]))
    ropes.append(rope_polyline([(0.243, -0.006), (-0.243, -0.006)]))
    ropes.append(rope_polyline([(0.246, -0.006), (0.246, 0.006)]))
    ropes.append(rope_polyline([(-0.246, -0.006), (-0.246, 0.006)]))
    # roll loop (driven by the front motor): strand A at x=+15 mm carries the RIGHT roll weight,
    # strand B at x=-15 mm carries the LEFT roll weight; both strands follow the concave in PTFE sleeves.
    ropes.append(arc_rope(0.015, -0.090, 0.093))
    ropes.append(arc_rope(-0.015, -0.093, 0.093))
    ropes.append(rope_polyline([(0.015, 0.096), (-0.015, 0.096)]))
    ropes.append(rope_polyline([(0.022, -0.087), (DRIVE_X - 0.004, -0.087), (DRIVE_X - 0.004, -0.026), (DRIVE_X, -0.017),
                                (DRIVE_X + 0.004, -0.026), (DRIVE_X + 0.004, -0.091), (-0.015, -0.091), (-0.015, -0.093)]))
    ropes.append(rope_polyline([(0.022, -0.087), (0.015, -0.090)]))
    return trimesh.util.concatenate(ropes)


def build_pulleys():
    p = [pulley(-DRIVE_X, DRIVE_Y, 0.010, 0.003), pulley(DRIVE_X, -DRIVE_Y, 0.010, 0.003)]
    for x, y in [(0.243, 0.006), (0.243, -0.006), (-0.243, 0.006), (-0.243, -0.006),
                 (0.015, 0.093), (-0.015, 0.093), (0.022, -0.087), (-0.015, -0.093),
                 (DRIVE_X, -0.087), (DRIVE_X, -0.091)]:
        p.append(pulley(x, y, 0.006))
    return trimesh.util.concatenate(p)


def build_inserts():
    ins = []
    for x, y in bolt_points():
        ins.append(ring((x, y, deck_z(x, y)), (0, 0, 1), 0.005, HOLE_D / 2 + 0.0002, T_DECK - 0.0004))
    return trimesh.util.concatenate(ins)


# ----------------------------------------------------------------------------- trucks (truck frame)
D_KP = np.array([np.cos(PIVOT_ANG), 0, -np.sin(PIVOT_ANG)])   # kingpin / pivot direction (down, outboard)
K0 = np.array([-0.020, 0, -0.006])     # kingpin enters the boss at the baseplate underside
P0 = np.array([0.028, 0, -0.010])      # pivot cup (34 mm from the kingpin line)
AXLE = np.array([0.0, 0, -AXLE_DROP])  # axle under the bolt-pattern centre
MOTOR_C = np.array([DRIVE_X - TRUCK_X, -DRIVE_Y, -0.016])   # motor axis right under its drive pulley
POD = dict(x0=-0.066, x1=-0.034, y0=-0.034, y1=0.014, z0=-0.026, z1=0.0)


def rounded_plate(x0, x1, y0, y1, r, z0, z1):
    poly = sg.box(x0 + r, y0 + r, x1 - r, y1 - r).buffer(r, resolution=8)
    m = trimesh.creation.extrude_polygon(poly, z1 - z0)
    m.apply_translation((0, 0, z0))
    return m


def truck_bolt_points():
    return [(sx * HOLE_DX / 2, sy * HOLE_DY / 2) for sx in (1, -1) for sy in (1, -1)]


def build_baseplate_housing():
    plate = rounded_plate(-0.034, 0.036, -0.029, 0.029, 0.006, -0.006, 0.0)
    boss = hull(cyl_between(K0 - 0.003 * D_KP, K0 + 0.010 * D_KP, 0.0105),
                box_at((K0[0], 0, -0.003), (0.024, 0.024, 0.006)))
    cup = hull(cyl_between(P0 - 0.004 * D_KP, P0 + 0.004 * D_KP, 0.0085),
               box_at((P0[0], 0, -0.003), (0.018, 0.018, 0.006)))
    # motor + battery pod: the "circled area" next to the kingpin boss, extended inboard below the deck
    pod_outer = box_at(((POD["x0"] + POD["x1"]) / 2, (POD["y0"] + POD["y1"]) / 2, (POD["z0"] + POD["z1"]) / 2),
                       (POD["x1"] - POD["x0"], POD["y1"] - POD["y0"], POD["z1"] - POD["z0"]))
    pod_join = hull(box_at((-0.034, -0.010, -0.006), (0.004, 0.040, 0.012)), boss)
    housing = union([plate, boss, cup, pod_outer, pod_join])
    wall = 0.0015
    pod_inner = box_at(((POD["x0"] + POD["x1"]) / 2, (POD["y0"] + POD["y1"]) / 2, (POD["z0"] + POD["z1"]) / 2 - 0.0005),
                       (POD["x1"] - POD["x0"] - 2 * wall, POD["y1"] - POD["y0"] - 2 * wall, POD["z1"] - POD["z0"] - wall - 0.001))
    holes = [cyl_between((x, y, 0.01), (x, y, -0.02), 0.0025) for x, y in truck_bolt_points()]
    kp_hole = cyl_between(K0 - 0.02 * D_KP, K0 + 0.02 * D_KP, 0.0048)
    shaft_hole = cyl_between(MOTOR_C + (0, 0, 0.0), MOTOR_C + (0, 0, 0.03), 0.002)
    return check(diff(housing, [pod_inner, kp_hole, shaft_hole] + holes), "baseplate")


def build_pod_contents():
    motor = cyl_between(MOTOR_C - (0, 0, 0.0085), MOTOR_C + (0, 0, 0.0085), 0.008)        # 16 x 17 mm brushless gearmotor
    shaft = cyl_between(MOTOR_C + (0, 0, 0.0085), MOTOR_C + (0, 0, 0.0205), 0.0015)
    battery = box_at((-0.0595, -0.010, -0.0135), (0.010, 0.040, 0.020))                     # 1S LiPo, ~400 mAh
    driver = box_at((-0.0420, 0.006, -0.0135), (0.010, 0.010, 0.020))                         # motor driver + MCU
    return motor, shaft, battery, driver


def build_kingpin_set():
    kp = cyl_between(K0 - 0.004 * D_KP, K0 + 0.050 * D_KP, 0.0048)
    nut = cyl_between(K0 + 0.043 * D_KP, K0 + 0.050 * D_KP, 0.0075, 6)
    bolts = []
    for x, y in truck_bolt_points():
        bolts.append(cyl_between((x, y, 0.0110), (x, y, -0.0144), 0.0024, 16))
        bolts.append(cyl_between((x, y, 0.0110), (x, y, 0.0070), 0.0045, 16))        # countersunk head
        bolts.append(cyl_between((x, y, -0.0060), (x, y, -0.0125), 0.0048, 6))      # lock nut
    return union([kp, nut]), union(bolts)


def build_hanger():
    seat = cyl_between(K0 + 0.022 * D_KP, K0 + 0.030 * D_KP, 0.0110)
    nose = cyl_between(P0 + 0.002 * D_KP, P0 + 0.020 * D_KP, 0.0055)
    axle_mid = cyl_between(AXLE + (0, -0.025, 0), AXLE + (0, 0.025, 0), 0.0115)
    body = hull(seat, nose, axle_mid)
    wings = hull(cyl_between(AXLE + (0, -HANGER_HALF, 0), AXLE + (0, HANGER_HALF, 0), 0.0095),
                 box_at(AXLE + (0, 0, 0.019), (0.012, 0.050, 0.002)))
    hanger = union([body, wings])
    kp_hole = cyl_between(K0 + 0.018 * D_KP, K0 + 0.034 * D_KP, 0.0060)
    hanger = diff(hanger, [kp_hole])
    axle = cyl_between(AXLE + (0, -AXLE_HALF, 0), AXLE + (0, AXLE_HALF, 0), 0.0040, 24)
    nuts = [cyl_between(AXLE + (0, s * (AXLE_HALF - 0.0065), 0), AXLE + (0, s * AXLE_HALF, 0), 0.0072, 6) for s in (1, -1)]
    rings = [ring(AXLE + (0, s * (HANGER_HALF + 0.0006), 0), (0, 1, 0), 0.0062, 0.0041, 0.0012) for s in (1, -1)]
    metal = union([hanger, axle] + nuts)
    bush = []
    for a, b in ((0.010, 0.0215), (0.0305, 0.042)):
        bush.append(ring(K0 + (a + b) / 2 * D_KP, D_KP, 0.0098, 0.0049, b - a))
    return check(metal, "hanger"), trimesh.util.concatenate(rings), trimesh.util.concatenate(bush)


# ----------------------------------------------------------------------------- wheel (wheel frame)
def build_wheel():
    """52 x 32 mm wheel: flat 15.5 mm contact patch, radiused shoulders, cored bearing seats."""
    hw = WHEEL_W / 2
    prof = [(0.0115, -hw), (0.0225, -hw), (0.0245, -hw + 0.003), (0.0256, -hw + 0.0065), (WHEEL_R, -PATCH / 2),
            (WHEEL_R, PATCH / 2), (0.0256, hw - 0.0065), (0.0245, hw - 0.003), (0.0225, hw), (0.0115, hw),
            (0.0115, 0.012), (0.0110, 0.012), (0.0110, -0.012), (0.0115, -0.012)]
    poly = sg.Polygon(prof)
    # revolve the (r, y) profile about y: sample angles
    n = 72
    V, F = [], []
    pr = np.array(prof)
    m = len(pr)
    for k in range(n):
        a = 2 * np.pi * k / n
        for r, y in pr:
            V.append((r * np.cos(a), y, r * np.sin(a)))
    for k in range(n):
        k2 = (k + 1) % n
        for i in range(m):
            i2 = (i + 1) % m
            a, b, c, d = k * m + i, k * m + i2, k2 * m + i2, k2 * m + i
            F += [[a, b, c], [a, c, d]]
    w = trimesh.Trimesh(np.array(V), np.array(F), process=True)
    trimesh.repair.fix_normals(w)
    check(w, "wheel")
    bearings = trimesh.util.concatenate([ring((0, s * 0.0085, 0), (0, 1, 0), 0.011, 0.004, 0.007) for s in (1, -1)])
    spacer = ring((0, 0, 0), (0, 1, 0), 0.0050, 0.0041, 0.010)
    return w, bearings, spacer


# ----------------------------------------------------------------------------- weights (their own frames)
def build_roll_weight():
    h = W_EACH / TUNGSTEN / (ROLL_L * ROLL_W)
    dphi = (ROLL_W / 2) / R_CONC
    return arc_bar(0.0, ROLL_L / 2, -dphi, dphi, R_CONC - h / 2, R_CONC + h / 2, cz=0.0, n=16), h


def build_yaw_weight():
    h = W_EACH / TUNGSTEN / (YAW_L * YAW_W)
    return box_at((0, 0, 0), (YAW_L, YAW_W, h)), h


def build_imu():
    return box_at((0, 0, 0), (0.020, 0.020, 0.0016))


# ----------------------------------------------------------------------------- mass properties
def mass_props(parts):
    """parts: list of (mesh, mass) or (point(3,), mass). Returns mass, com, inertia about com (link frame)."""
    tot = sum(m for _, m in parts)
    com = sum(m * (g.center_mass if isinstance(g, trimesh.Trimesh) else np.asarray(g)) for g, m in parts) / tot
    I = np.zeros((3, 3))
    for g, m in parts:
        if isinstance(g, trimesh.Trimesh):
            g = g.copy()
            g.density = m / g.volume
            Ic, c = g.moment_inertia, g.center_mass
        else:
            Ic, c = np.zeros((3, 3)), np.asarray(g)
        r = c - com
        I += Ic + m * (r @ r * np.eye(3) - np.outer(r, r))
    return tot, com, I


def inertial_xacro(name, mass, com, I):
    """A xacro macro that emits the <inertial> block for this part (origin at the CoM, link-frame axes)."""
    return (f'  <xacro:macro name="{name}_inertial">\n'
            f'    <inertial>\n'
            f'      <origin xyz="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}" rpy="0 0 0"/>\n'
            f'      <mass value="{mass:.6f}"/>\n'
            f'      <inertia ixx="{I[0, 0]:.8e}" ixy="{I[0, 1]:.8e}" ixz="{I[0, 2]:.8e}" '
            f'iyy="{I[1, 1]:.8e}" iyz="{I[1, 2]:.8e}" izz="{I[2, 2]:.8e}"/>\n'
            f'    </inertial>\n'
            f'  </xacro:macro>\n')


def export(m, name):
    m.export(os.path.join(MESH_DIR, name + ".stl"))


def main():
    print("deck ...", flush=True)
    shell = build_deck(); export(shell, "deck_shell")
    rails = build_rails(); export(rails, "rails")
    ropes = build_ropes(); export(ropes, "ropes")
    pulleys = build_pulleys(); export(pulleys, "pulleys")
    inserts = build_inserts(); export(inserts, "inserts")
    rope_and_pulleys = trimesh.util.concatenate([ropes, pulleys])
    deck = mass_props([(shell, M["shell"]), (rails, M["rails"]), (rope_and_pulleys, M["rope"]), (inserts, M["inserts"])])

    print("trucks ...", flush=True)
    base = build_baseplate_housing(); export(base, "baseplate")
    motor, shaft, battery, driver = build_pod_contents()
    export(trimesh.util.concatenate([motor, shaft]), "motor"); export(battery, "battery"); export(driver, "driver")
    kingpin, bolts = build_kingpin_set(); export(kingpin, "kingpin"); export(bolts, "bolts")
    base_mp = mass_props([(base, M["baseplate"]), (kingpin, M["kingpin"]), (bolts, M["bolts"]), (motor, M["motor"]),
                          (shaft, M["drive"]), (battery, M["battery"]), (driver, M["driver"])])
    hanger, rings, bush = build_hanger(); export(hanger, "hanger"); export(rings, "speed_rings"); export(bush, "bushings")
    hanger_mp = mass_props([(hanger, M["hanger"]), (bush, M["bushings"])])

    print("wheels, weights ...", flush=True)
    wheel, bearings, spacer = build_wheel(); export(wheel, "wheel"); export(bearings, "bearings")
    wheel_mp = mass_props([(wheel, M["urethane"]), (bearings, M["bearings"]), (spacer, M["spacer"])])
    rw, rh = build_roll_weight(); export(rw, "roll_weight")
    yw, yh = build_yaw_weight(); export(yw, "yaw_weight")
    imu = build_imu(); export(imu, "imu")
    rw_mp = mass_props([(rw, W_EACH)])
    yw_mp = mass_props([(yw, W_EACH)])
    imu_mp = mass_props([(imu, M["imu"])])

    phi_in, phi_out = np.arcsin(ROLL_Y_IN / R_CONC), np.arcsin(ROLL_Y_OUT / R_CONC)
    phi_home = (phi_in + phi_out) / 2
    x_home = (YAW_X_IN + YAW_X_OUT) / 2
    kick_mid = (KICK_START + HALF_LEN) / 2
    total = deck[0] + 2 * (base_mp[0] + hanger_mp[0]) + 4 * wheel_mp[0] + 4 * W_EACH + M["imu"]

    with open(os.path.join(URDF_DIR, "generated_properties.xacro"), "w") as f:
        f.write('<?xml version="1.0"?>\n<!-- GENERATED by tools/generate_model.py - do not edit by hand -->\n'
                '<robot xmlns:xacro="http://www.ros.org/wiki/xacro">\n')
        f.write(f'  <!-- board total mass {total:.4f} kg -->\n')
        for k, v in dict(deck_half_thickness=T_DECK / 2, concave_radius=R_CONC, truck_x=TRUCK_X, axle_drop=AXLE_DROP,
                         wheel_y=WHEEL_Y, wheel_r=WHEEL_R, wheel_w=WHEEL_W,
                         roll_phi_home=phi_home, roll_lower=phi_in - phi_home, roll_upper=phi_out - phi_home,
                         yaw_x_home=x_home, yaw_lower=YAW_X_IN - x_home, yaw_upper=YAW_X_OUT - x_home,
                         imu_z=-(T_DECK / 2 - SKIN_BOT) + 0.0008, kick_start=KICK_START, kick_angle=KICK_ANG,
                         half_length=HALF_LEN, kick_cx=float(centreline(np.array(kick_mid))[0]),
                         kick_cz=float(centreline(np.array(kick_mid))[1]), kick_len=HALF_LEN - KICK_START,
                         pod_x=(POD["x0"] + POD["x1"]) / 2, pod_y=(POD["y0"] + POD["y1"]) / 2,
                         pod_z=(POD["z0"] + POD["z1"]) / 2, pod_sx=POD["x1"] - POD["x0"],
                         pod_sy=POD["y1"] - POD["y0"], pod_sz=POD["z1"] - POD["z0"]).items():
            f.write(f'  <xacro:property name="{k}" value="{v:.6f}"/>\n')
        for name, mp in (("deck", deck), ("baseplate", base_mp), ("hanger", hanger_mp), ("wheel", wheel_mp),
                         ("roll_weight", rw_mp), ("yaw_weight", yw_mp), ("imu", imu_mp)):
            f.write(inertial_xacro(name, *mp))
        f.write("</robot>\n")
    print(f"deck {deck[0]:.3f} kg, truck {base_mp[0] + hanger_mp[0]:.3f} kg each, wheel {wheel_mp[0]:.3f} kg, "
          f"weights 4 x {W_EACH:.4f} kg -> total {total:.4f} kg")
    print(f"roll weight {rh * 1000:.2f} mm thick, yaw weight {yh * 1000:.2f} mm thick; deck shell volume {shell.volume * 1e6:.0f} cm3")
    print(f"roll travel {np.degrees(phi_in):.2f}..{np.degrees(phi_out):.2f} deg on R={R_CONC} m; yaw travel {YAW_X_IN}..{YAW_X_OUT} m")


if __name__ == "__main__":
    main()
