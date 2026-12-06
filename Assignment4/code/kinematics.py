"""Part 2 (E5-E8): forward kinematics, inverse kinematics, Jacobian, singularity.

Run it directly to print all the answers:
    python code/kinematics.py
"""
import math
import numpy as np

from robot_params import (L1, L2, LG, SHOULDER_DX, SHOULDER_DY, X_BASE_0, R_WHEEL, MILK_POS)


def deg(a):
    return math.degrees(a)


def shoulder(x_base):
    return x_base + SHOULDER_DX, SHOULDER_DY


# ---------------------------------------------------------------- E5
def fk(x_base, q):
    """TCP pose [x, y, phi] for base position x_base and joint angles q = [q1, q2, q3]."""
    q1, q2, q3 = q
    xs, ys = shoulder(x_base)
    x = xs + L1 * math.cos(q1) + L2 * math.cos(q1 + q2) + LG * math.cos(q1 + q2 + q3)
    y = ys + L1 * math.sin(q1) + L2 * math.sin(q1 + q2) + LG * math.sin(q1 + q2 + q3)
    return np.array([x, y, q1 + q2 + q3])


def joint_positions(x_base, q):
    """shoulder, elbow, wrist, tcp points (handy for plotting and lever arms)"""
    q1, q2, q3 = q
    xs, ys = shoulder(x_base)
    elbow = (xs + L1 * math.cos(q1), ys + L1 * math.sin(q1))
    wrist = (elbow[0] + L2 * math.cos(q1 + q2), elbow[1] + L2 * math.sin(q1 + q2))
    tcp = (wrist[0] + LG * math.cos(q1 + q2 + q3), wrist[1] + LG * math.sin(q1 + q2 + q3))
    return [(xs, ys), elbow, wrist, tcp]


# ---------------------------------------------------------------- E6
def ik(x_base, target, phi=0.0, elbow_up=True):
    """IK for a TCP position + gripper angle phi. Returns (q1, q2, q3) or None if out of reach."""
    xs, ys = shoulder(x_base)
    # step back from the TCP along the gripper to get the wrist
    xw = target[0] - LG * math.cos(phi)
    yw = target[1] - LG * math.sin(phi)
    dx, dy = xw - xs, yw - ys
    d2 = dx * dx + dy * dy
    c2 = (d2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
    if abs(c2) > 1:
        return None
    q2 = math.acos(c2)
    if elbow_up:
        q2 = -q2           # elbow-up means q2 < 0 here (elbow above the shoulder-wrist line)
    q1 = math.atan2(dy, dx) - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
    q3 = phi - q1 - q2
    return q1, q2, q3


def wrist_distance(x_base, target, phi=0.0):
    xs, ys = shoulder(x_base)
    xw = target[0] - LG * math.cos(phi)
    yw = target[1] - LG * math.sin(phi)
    return math.hypot(xw - xs, yw - ys), (xw, yw)


# ---------------------------------------------------------------- E7
def jacobian(q):
    """3x3 analytical Jacobian of [x, y, phi] w.r.t. [q1, q2, q3] (base fixed)"""
    q1, q2, q3 = q
    s1, s12, s123 = math.sin(q1), math.sin(q1 + q2), math.sin(q1 + q2 + q3)
    c1, c12, c123 = math.cos(q1), math.cos(q1 + q2), math.cos(q1 + q2 + q3)
    return np.array([
        [-L1 * s1 - L2 * s12 - LG * s123, -L2 * s12 - LG * s123, -LG * s123],
        [L1 * c1 + L2 * c12 + LG * c123, L2 * c12 + LG * c123, LG * c123],
        [1.0, 1.0, 1.0],
    ])


def numeric_jacobian(x_base, q, eps=1e-7):
    """finite differences, just to double check the analytical one"""
    J = np.zeros((3, 3))
    f0 = fk(x_base, q)
    for i in range(3):
        dq = list(q)
        dq[i] += eps
        J[:, i] = (fk(x_base, dq) - f0) / eps
    return J


# ---------------------------------------------------------------- run everything
def main():
    np.set_printoptions(precision=4, suppress=True)
    target = MILK_POS

    print("=== E5 forward kinematics check ===")
    print("q = 0 (arm stretched):", fk(X_BASE_0, (0, 0, 0)), " -> x = 0.45 + 0.97 = 1.42 expected")

    print("\n=== E6 inverse kinematics ===")
    d0, w0 = wrist_distance(X_BASE_0, target)
    print(f"base at {X_BASE_0} m: wrist target = ({w0[0]:.2f}, {w0[1]:.2f}), "
          f"shoulder-wrist distance = {d0:.4f} m, L1 + L2 = {L1 + L2:.2f} m -> reachable: {d0 <= L1 + L2}")

    xb = 0.55
    d1, w1 = wrist_distance(xb, target)
    q = ik(xb, target, phi=0.0, elbow_up=True)
    print(f"base at {xb} m: distance = {d1:.4f} m -> reachable: {d1 <= L1 + L2}")
    print(f"elbow-up solution: q1 = {deg(q[0]):.2f} deg, q2 = {deg(q[1]):.2f} deg, q3 = {deg(q[2]):.2f} deg")
    print(f"                   (rad: {q[0]:.4f}, {q[1]:.4f}, {q[2]:.4f})")
    print("check with FK:", fk(xb, q), " target = (1.48, 0.82, 0)")

    print("\n=== E7 Jacobian + joint velocities ===")
    J = jacobian(q)
    print("J(q) =\n", J)
    print("max difference to numerical Jacobian:", np.abs(J - numeric_jacobian(xb, q)).max())
    print(f"det J = {np.linalg.det(J):.5f}  (formula L1*L2*sin(q2) = {L1 * L2 * math.sin(q[1]):.5f})")
    xdot = np.array([0.15, 0.0, 0.0])
    qdot = np.linalg.solve(J, xdot)
    print("q_dot = J^-1 [0.15, 0, 0] =", qdot, "rad/s")
    print("        in deg/s:", np.degrees(qdot))
    print("check J q_dot =", J @ qdot)

    print("\n=== E8 singularity + base compensation ===")
    far = (1.67, 0.45)
    d2, w2 = wrist_distance(X_BASE_0, far)
    reach = L1 + L2 + LG
    xs0, ys0 = shoulder(X_BASE_0)
    print(f"target {far}, shoulder at ({xs0:.2f}, {ys0:.2f}): horizontal distance shoulder -> TCP = {far[0] - xs0:.2f} m")
    print(f"max reach L1 + L2 + Lg = {reach:.2f} m -> arm must be fully stretched (q = 0,0,0) and still misses by "
          f"{far[0] - shoulder(X_BASE_0)[0] - reach:.2f} m")
    Js = jacobian((0, 0, 0))
    print("J at the stretched pose =\n", Js, "\ndet =", round(np.linalg.det(Js), 10))
    print("first row (x direction) =", Js[0], "-> no joint velocity moves the TCP in +x")

    # where must the base be so that q2 = -45 deg and phi = 0 lands on the carton?
    q2 = math.radians(-45)
    d_needed = math.sqrt(L1 ** 2 + L2 ** 2 + 2 * L1 * L2 * math.cos(q2))
    xw, yw = far[0] - LG, far[1]          # wrist, gripper horizontal
    # wrist is at shoulder height (0.45), so the shoulder must be exactly d_needed to the left of it
    xs_needed = xw - math.sqrt(d_needed ** 2 - (yw - SHOULDER_DY) ** 2)
    xb_needed = xs_needed - SHOULDER_DX
    dxb = xb_needed - X_BASE_0
    dphi = dxb / R_WHEEL
    qs = ik(xb_needed, far, phi=0.0, elbow_up=True)
    print(f"shoulder-wrist distance with q2 = -45 deg: {d_needed:.4f} m")
    print(f"base must go to x_base = {xb_needed:.4f} m -> delta x_base = {dxb:.4f} m")
    print(f"wheel rotation = {dphi:.4f} rad = {deg(dphi):.1f} deg")
    print(f"resulting joints: q1 = {deg(qs[0]):.2f}, q2 = {deg(qs[1]):.2f}, q3 = {deg(qs[2]):.2f} deg, "
          f"det J = {np.linalg.det(jacobian(qs)):.4f}")
    print("FK check:", fk(xb_needed, qs))


if __name__ == "__main__":
    main()
