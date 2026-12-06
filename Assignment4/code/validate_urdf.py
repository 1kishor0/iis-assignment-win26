"""Check my hand calculations against the URDF model.

 - kinematics: forward kinematics of the URDF (yourdfpy) vs. my fk() / jacobian()
 - dynamics:   Pinocchio (rigid body dynamics library) on the same URDF vs. dynamics.py

The tutorial says kinematics can be checked in the URDF viewer and dynamics in the
semantic digital twin (next tutorial). I don't have either here, so I use these two
libraries on the same URDF instead.

    python code/validate_urdf.py
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
URDF_DIR = os.path.join(HERE, "..", "urdf")
sys.path.insert(0, HERE)

from robot_params import G, L1, L2, LG, M_MILK, M_TOTAL, MILK_POS, R_WHEEL
from kinematics import fk, ik, jacobian
from dynamics import gravity_torques, elbow_inertia, wheel_torque


def build_urdf(xacro_file, out_file):
    import xacro
    doc = xacro.process_file(os.path.join(URDF_DIR, xacro_file))
    path = os.path.join(URDF_DIR, out_file)
    with open(path, "w") as f:
        f.write(doc.toprettyxml(indent="  "))
    return path


# ------------------------------------------------------------------ kinematics
def check_kinematics(verbose=True):
    import yourdfpy
    robot = yourdfpy.URDF.load(build_urdf("system.xacro", "system.urdf"))

    def urdf_tcp(x_base, q):
        cfg = {"base_x_joint": x_base, "shoulder_joint": q[0], "elbow_joint": q[1],
               "wrist_joint": q[2], "upper_finger_joint": 0.04}
        robot.update_cfg(cfg)
        T = robot.get_transform("tcp_link", "world")
        phi = math.atan2(T[2, 0], T[0, 0])        # direction of the gripper in the x-z plane
        return np.array([T[0, 3], T[2, 3], phi]), robot.cfg

    cases = [("stretched, base 0.30", 0.30, (0.0, 0.0, 0.0)),
             ("E6 grasp, base 0.55", 0.55, ik(0.55, MILK_POS)),
             ("E8 after base move", 0.6145, ik(0.6145, (1.67, 0.45))),
             ("random pose", 0.40, (0.3, -1.1, 0.5))]
    worst = 0.0
    if verbose:
        print("pose                    my fk (x, y, phi)            URDF tcp_link (x, z, phi)     diff")
    for name, xb, q in cases:
        mine = fk(xb, q)
        urdf, _cfg = urdf_tcp(xb, q)
        diff = np.abs(mine - urdf).max()
        worst = max(worst, diff)
        if verbose:
            print(f"{name:22s} {np.round(mine, 4)!s:28s} {np.round(urdf, 4)!s:28s} {diff:.1e}")

    # wheels follow the base (mimic joint): moving the base by dx turns them by dx / r_w
    robot.update_cfg({"base_x_joint": 0.30 + 0.3145})
    wheel = robot.get_transform("front_wheel_link", "base_link")
    wheel_angle = math.atan2(-wheel[2, 0], wheel[0, 0])
    if verbose:
        print(f"\nmimic check: wheel angle in the URDF at x_base = 0.6145 m is {wheel_angle:.4f} rad, "
              f"x_base / r_w = {0.6145 / R_WHEEL:.4f} rad = {math.remainder(0.6145 / R_WHEEL, 2 * math.pi):.4f} rad "
              f"(after removing full turns) -> wheels roll without slipping")
    return worst


# ------------------------------------------------------------------ dynamics
def check_dynamics(verbose=True):
    import pinocchio as pin
    model = pin.buildModelFromUrdf(build_urdf("robot.xacro", "robot.urdf"))
    data = model.createData()
    model.gravity.linear = np.array([0, 0, -G])

    def idx_q(name):
        return model.joints[model.getJointId(name)].idx_q

    def idx_v(name):
        return model.joints[model.getJointId(name)].idx_v

    def config(x_base, q):
        c = pin.neutral(model)
        c[idx_q("base_x_joint")] = x_base
        for n, v in zip(["shoulder_joint", "elbow_joint", "wrist_joint"], q):
            c[idx_q(n)] = v
        return c

    arm = [idx_v(n) for n in ["shoulder_joint", "elbow_joint", "wrist_joint"]]
    base = idx_v("base_x_joint")
    wheels = [idx_v("front_wheel_joint"), idx_v("rear_wheel_joint")]
    v0 = np.zeros(model.nv)

    out = {}

    # E9: base acceleration 0.8 m/s^2, arm not moving
    qc = config(0.30, (0, 0, 0))
    a = np.zeros(model.nv)
    a[base] = 0.8
    tau = pin.rnea(model, data, qc, v0, a)
    out["E9 F_wheel (no wheel inertia)"] = (wheel_torque(0.8)[0], tau[base])
    # same, but the wheels really roll (a_wheel = a / r): their spin inertia also needs force
    a2 = a.copy()
    for w in wheels:
        a2[w] = 0.8 / R_WHEEL
    tau2 = pin.rnea(model, data, qc, v0, a2)
    f_with_wheels = tau2[base] + sum(tau2[w] for w in wheels) / R_WHEEL
    if verbose:
        print(f"total mass in the URDF: {sum(i.mass for i in model.inertias):.4f} kg (sheet: {M_TOTAL})")

    # E10: gravity torques at the stretched pose
    g_urdf = pin.rnea(model, data, qc, v0, np.zeros(model.nv))[arm]
    g_mine = gravity_torques((0, 0, 0))
    for i, n in enumerate(["shoulder", "elbow", "wrist"]):
        out[f"E10 tau_g {n}"] = (g_mine[i], g_urdf[i])

    # E11: elbow acceleration 1.5 rad/s^2
    a = np.zeros(model.nv)
    a[arm[1]] = 1.5
    tau = pin.rnea(model, data, qc, v0, a)
    M = pin.crba(model, data, qc)
    out["E11 I22"] = (elbow_inertia(), M[arm[1], arm[1]])
    out["E11 tau_2"] = (elbow_inertia() * 1.5 + g_mine[1], tau[arm[1]])

    # E15: payload torques with Pinocchio's own Jacobian of the TCP frame
    q6 = ik(0.55, MILK_POS)
    qc6 = config(0.55, q6)
    pin.computeJointJacobians(model, data, qc6)
    pin.updateFramePlacements(model, data)
    Jf = pin.getFrameJacobian(model, data, model.getFrameId("tcp_link"), pin.LOCAL_WORLD_ALIGNED)
    J_urdf = np.vstack([Jf[0, arm], Jf[2, arm], -Jf[4, arm]])   # rows: vx, vz, rotation about -y
    f_ext = np.array([0, -M_MILK * G, 0])
    d_mine = -jacobian(q6).T @ f_ext
    d_urdf = -J_urdf.T @ f_ext
    for i, n in enumerate(["shoulder", "elbow", "wrist"]):
        out[f"E15 delta tau {n}"] = (d_mine[i], d_urdf[i])
    out["E7 Jacobian (max abs diff)"] = (0.0, np.abs(J_urdf - jacobian(q6)).max())

    if verbose:
        print(f"{'quantity':32s} {'my calculation':>15s} {'Pinocchio/URDF':>15s}")
        for k, (m, u) in out.items():
            print(f"{k:32s} {m:15.4f} {u:15.4f}")
        print(f"\nextra: with the wheels' spin inertia (rolling, a_w = a / r_w) the base needs "
              f"{f_with_wheels:.3f} N instead of {wheel_torque(0.8)[0]:.3f} N")
        print("extra: shoulder torque caused by the elbow acceleration (M12 * q2_dd) =",
              f"{M[arm[0], arm[1]] * 1.5:.4f} Nm  -> the 'diagonal' approximation ignores this")
    return out


if __name__ == "__main__":
    print("=== kinematics: my equations vs. URDF ===")
    w = check_kinematics()
    print(f"largest difference: {w:.1e}")
    print("\n=== dynamics: my equations vs. Pinocchio on the URDF ===")
    check_dynamics()
