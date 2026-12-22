#!/usr/bin/env python3
"""Cross-check the URDF in MuJoCo (no ROS needed) and write config/flicks.yaml.

1. Expands urdf/skateboard.urdf.xacro, loads it in MuJoCo with a free-floating deck, re-creates the
   two mimic couplings as equality constraints, holds the actuated joints with the same PD as the
   ros2_control config.
2. Reports mass, CoM and inertia about the CoM (weights at home / fully in / fully out).
3. Solves the 'clean' release spin for kickflip, varial flip and tre flip, then repeats each flip the way
   scripts/flick.py does it in Gazebo (a one-step torque impulse on the deck) and checks it lands the same.
4. Writes config/flicks.yaml (inertia + clean spins) used by scripts/flick.py, and renders doc/*.png.

Usage:  python3 tools/validate_mujoco.py      (needs: mujoco, numpy, scipy, matplotlib, xacro)
Outside a ROS install, put a stand-in ament_index_python on PYTHONPATH (see README).
"""
import os
import re
import subprocess
import sys
import numpy as np
import mujoco

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DT = 0.001
LEADERS = ["roll_weight_left_joint", "yaw_weight_front_joint"]
# One motor per mirrored pair, acting on the leader joint; the mimic equality constraint (the rope loop) carries
# half of it to the partner. So gains and force limit are for the PAIR: 2 x the per-weight values in
# config/controllers.yaml (p, d) and the URDF effort limit (15 N per weight -> one 30 N motor).
GAINS = {"roll_weight_left_joint": (2 * 4540.0, 2 * 29.6, 2 * 7.1475),
         "yaw_weight_front_joint": (2 * 20000.0, 2 * 130.0, 2 * 15.0)}
TRICKS = {"kickflip": (np.eye(3), 0.30, (2 * np.pi / 0.30, 0.0, 0.0)),
          "varial_flip": (np.diag([-1.0, -1.0, 1.0]), 0.33, (2 * np.pi / 0.33, 0.0, np.pi / 0.33)),
          "tre_flip": (np.eye(3), 0.36, (2 * np.pi / 0.36, 0.0, 2 * np.pi / 0.36))}


def load_model():
    urdf = subprocess.run(["xacro", os.path.join(PKG, "urdf", "skateboard.urdf.xacro"), "use_gazebo:=false"],
                          check=True, capture_output=True, text=True).stdout
    urdf = urdf.replace("package://skateboard_sim/", PKG + "/")
    urdf = re.sub(r"<robot name=\"skateboard\">", '<robot name="skateboard"><mujoco><compiler discardvisual="false" '
                  'balanceinertia="false" fusestatic="true"/></mujoco>', urdf, count=1)
    spec = mujoco.MjSpec.from_string(urdf)
    deck = spec.body("deck")
    deck.add_freejoint()
    spec.option.timestep = DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_RK4
    spec.option.gravity = [0, 0, 0]
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1600, 1000
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    # The URDF importer already turns the <mimic> tags into joint equalities (the rope loops); only add our own if
    # it did not, so each pair is coupled exactly once.
    have = {(e.name1, e.name2) for e in spec.equalities}
    for follower, leader, k in (("roll_weight_right_joint", "roll_weight_left_joint", -1.0),
                                ("yaw_weight_rear_joint", "yaw_weight_front_joint", 1.0)):
        if (follower, leader) in have:
            continue
        eq = spec.add_equality()
        eq.type = mujoco.mjtEq.mjEQ_JOINT
        eq.name1, eq.name2 = follower, leader
        eq.data[0:5] = [0.0, k, 0.0, 0.0, 0.0]
    for j in LEADERS:
        a = spec.add_actuator()
        a.name = j
        a.target = j
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.ctrlrange = [-GAINS[j][2], GAINS[j][2]]
        a.ctrllimited = True
        # the importer turns the URDF effort limit (per WEIGHT) into a force cap on the leader joint; the leader's
        # motor drives the whole pair, so lift that cap to the pair's force (ctrlrange is the real limit)
        spec.joint(j).actfrcrange = [-GAINS[j][2], GAINS[j][2]]
    m = spec.compile()
    return m, mujoco.MjData(m), spec


def jid(m, name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)


def set_weights(m, d, u):
    """u in [-1, 1] per leader: -1 fully in, 0 home, +1 fully out (followers mirrored)."""
    for name, val in zip(LEADERS, u):
        j = jid(m, name)
        lo, hi = m.jnt_range[j]
        d.qpos[m.jnt_qposadr[j]] = val * hi if val >= 0 else -val * lo
    for f, l, k in (("roll_weight_right_joint", "roll_weight_left_joint", -1.0), ("yaw_weight_rear_joint", "yaw_weight_front_joint", 1.0)):
        d.qpos[m.jnt_qposadr[jid(m, f)]] = k * d.qpos[m.jnt_qposadr[jid(m, l)]]


def system_inertia(m, d):
    """Total mass, CoM (deck frame) and inertia about the CoM (deck frame)."""
    mujoco.mj_forward(m, d)
    com = d.subtree_com[1].copy()
    I = np.zeros((3, 3))
    for b in range(1, m.nbody):
        R = d.ximat[b].reshape(3, 3)
        r = d.xipos[b] - com
        I += R @ np.diag(m.body_inertia[b]) @ R.T + m.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
    Rd = d.xmat[1].reshape(3, 3)
    return m.body_subtreemass[1], Rd.T @ (com - d.xpos[1]), Rd.T @ I @ Rd


def reset(m, d, u=(0, 0)):
    mujoco.mj_resetData(m, d)
    d.qpos[2] = 1.5
    d.qpos[3] = 1.0
    set_weights(m, d, u)
    mujoco.mj_forward(m, d)


def hold_step(m, d, targets):
    for a, name in enumerate(LEADERS):
        j = jid(m, name)
        kp, kd, lim = GAINS[name]
        q, qd = d.qpos[m.jnt_qposadr[j]], d.qvel[m.jnt_dofadr[j]]
        d.ctrl[a] = np.clip(kp * (targets[a] - q) - kd * qd, -lim, lim)
    mujoco.mj_step(m, d)


def fly(m, d, T, w0=None, impulse=None):
    """Weights held at home. Either set the initial spin directly (w0, body frame) or apply a one-step
    torque impulse on the deck like scripts/flick.py does in Gazebo (impulse = angular momentum, world)."""
    reset(m, d)
    if w0 is not None:
        d.qvel[3:6] = w0
        mujoco.mj_forward(m, d)
    if impulse is not None:
        d.xfrc_applied[1, 3:6] = np.asarray(impulse) / DT
        hold_step(m, d, [0.0, 0.0])
        d.xfrc_applied[1, :] = 0
    while d.time < T - 1e-9:
        hold_step(m, d, [0.0, 0.0])
    return d.xmat[1].reshape(3, 3).copy()


def geodesic_deg(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def solve_clean(m, d, trick):
    from scipy.optimize import least_squares
    Rt, T, g = TRICKS[trick]
    g = np.array(g)
    lo = np.array([0.8 * g[0], -6.0, (0.5 * g[2] if g[2] > 0 else -3.0)])
    hi = np.array([1.3 * g[0], 6.0, (1.6 * g[2] if g[2] > 0 else 3.0)])
    best = None
    for dp in (0.0, 2.0, -2.0, 4.0):
        x0 = np.clip(g + np.array([0, dp, 0]), lo + 1e-6, hi - 1e-6)
        r = least_squares(lambda w: (fly(m, d, T, w0=w) - Rt).ravel(), x0, bounds=(lo, hi), diff_step=1e-4)
        if best is None or r.cost < best.cost:
            best = r
        if r.cost < 1e-10:
            break
    return best.x, fly(m, d, T, w0=best.x)


def render(m, d):
    os.environ.setdefault("MUJOCO_GL", "egl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = mujoco.Renderer(m, 900, 1400)
    def shot(u, az, el, dist, look=(0, 0, 1.5)):
        reset(m, d, u)
        cam = mujoco.MjvCamera(); cam.lookat[:] = look
        cam.azimuth, cam.elevation, cam.distance = az, el, dist
        opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[1] = 1   # visual geoms only
        r.update_scene(d, camera=cam, scene_option=opt)
        return r.render()
    views = [("Perspective, weights at home", shot((0, 0), 140, -24, 1.0)),
             ("From below: trucks, motor pods, wheels", shot((0, 0), 140, 30, 1.0)),
             ("Top: both pairs fully IN", shot((-1, -1), 90, -89.9, 0.95)),
             ("Top: both pairs fully OUT", shot((1, 1), 90, -89.9, 0.95)),
             ("Side: 20 deg kicks on a 70 mm radius", shot((0, 0), 90, -2, 0.95, (0, 0, 1.51))),
             ("Underside (deck see-through): rope loops, pulleys, pods", shot((0, 0), 90, 89.9, 0.95)),
             ("Truck close-up: kingpin boss + motor/battery pod", shot((0, 0), 215, 18, 0.30, (0.19, -0.01, 1.48))),
             ("Centre close-up: IMU in the cross, rails, ropes", shot((0, 0), 120, -55, 0.26, (0.0, 0.0, 1.5)))]
    fig, axes = plt.subplots(4, 2, figsize=(13, 17))
    for ax, (t, img) in zip(axes.flat, views):
        ax.imshow(img[110:-110, 150:-150]); ax.axis("off")
        ax.set_title(t, loc="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.join(PKG, "doc"), exist_ok=True)
    out = os.path.join(PKG, "doc", "model_views.png")
    fig.savefig(out, dpi=100)
    return out


def main():
    m, d, _ = load_model()
    print(f"bodies {m.nbody - 1}, dofs {m.nv}")
    out = {}
    for label, u in (("home", (0, 0)), ("all_in", (-1, -1)), ("all_out", (1, 1))):
        reset(m, d, u)
        M, com, I = system_inertia(m, d)
        out[label] = I
        print(f"{label:8s} mass {M:.4f} kg  CoM {np.round(com * 1000, 2)} mm  Ixx {I[0, 0]:.5f} Iyy {I[1, 1]:.5f} Izz {I[2, 2]:.5f}"
              f"  max off-diag {np.abs(I - np.diag(np.diag(I))).max():.1e}")
    print("ratio out/in (roll, pitch, yaw):", np.round(np.diag(out["all_out"]) / np.diag(out["all_in"]), 3))
    I_home = out["home"]

    lines = ["# GENERATED by tools/validate_mujoco.py from the URDF.",
             "# inertia_home: whole board about its centre of mass, deck axes, weights at home (kg m^2)",
             "# clean_spin: release spin (deck frame, rad/s) that lands each trick perfectly with the weights",
             "#             held at home; catch_time in s. flick.py turns spin into an angular impulse I*w.",
             "inertia_home:"]
    for row in I_home:
        lines.append(f"  - [{row[0]:.8e}, {row[1]:.8e}, {row[2]:.8e}]")
    lines.append("tricks:")
    for trick, (Rt, T, _) in TRICKS.items():
        w, R = solve_clean(m, d, trick)
        err = geodesic_deg(Rt, R)
        R_imp = fly(m, d, T, impulse=I_home @ w)
        imp_err = geodesic_deg(R, R_imp)
        print(f"{trick:12s} clean spin {np.round(w, 2)} rad/s -> lands {err:.1f} deg from flat target; "
              f"same flip via one-step torque impulse differs by {imp_err:.2f} deg")
        lines += [f"  {trick}:", f"    catch_time: {T}", f"    clean_spin: [{w[0]:.4f}, {w[1]:.4f}, {w[2]:.4f}]",
                  f"    clean_landing_error_deg: {err:.2f}"]
    with open(os.path.join(PKG, "config", "flicks.yaml"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote config/flicks.yaml")
    print("rendered", render(m, d))


if __name__ == "__main__":
    main()
