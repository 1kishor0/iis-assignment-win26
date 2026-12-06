"""Part 4 (E12-E15): lifting the milk carton without slip and without crushing it.

    python code/grasping.py
"""
import math
import numpy as np

from robot_params import G, M_MILK, MILK_W, MU_DRY, MU_WET, K_OBJ, DD_MAX, MILK_POS
from kinematics import ik, jacobian, joint_positions
from dynamics import gravity_torques


def min_normal_force(mu, a_y, m=M_MILK):
    """two finger pads: 2 mu Fn >= m (g + a)  ->  Fn_min per finger"""
    return m * (G + a_y) / (2 * mu)


def max_normal_force(k=K_OBJ, dd_max=DD_MAX):
    """carton wall = spring, Fn = k * dd -> force where it starts to dent"""
    return k * dd_max


def grip_width(fn, k=K_OBJ, w=MILK_W):
    """finger distance when each wall is pushed in by dd = Fn / k"""
    return w - 2 * fn / k


def main():
    a_y = 2.0

    print("=== E12 minimum grasp force (dry) ===")
    weight = M_MILK * G
    need = M_MILK * (G + a_y)
    fmin = min_normal_force(MU_DRY, a_y)
    print(f"weight m g = {weight:.3f} N, needed vertical force m (g + a) = {need:.3f} N")
    print(f"Fn_min = {need:.3f} / (2 * {MU_DRY}) = {fmin:.2f} N per finger")

    print("\n=== E13 force corridor and finger width ===")
    fmax = max_normal_force()
    print(f"Fn_max = k dd_max = {K_OBJ} * {DD_MAX} = {fmax:.1f} N")
    print(f"corridor [Fn_min, Fn_max] = [{fmin:.2f}, {fmax:.2f}] N")
    print(f"indentation per side: {1000 * fmin / K_OBJ:.1f} mm ... {1000 * DD_MAX:.1f} mm")
    print(f"finger width window: w_grip = {grip_width(fmax) * 1000:.1f} mm ... {grip_width(fmin) * 1000:.1f} mm "
          f"(carton is {MILK_W * 1000:.0f} mm wide)")
    print(f"safety margin: Fn_max / Fn_min = {fmax / fmin:.2f}")

    print("\n=== E14 wet carton ===")
    fwet = min_normal_force(MU_WET, a_y)
    print(f"Fn_min (wet, a = 2.0) = {need:.3f} / (2 * {MU_WET}) = {fwet:.2f} N  vs  Fn_max = {fmax:.1f} N")
    print(f"needed indentation = {1000 * fwet / K_OBJ:.1f} mm > {1000 * DD_MAX:.0f} mm -> carton would dent: {fwet > fmax}")
    f_hold = min_normal_force(MU_WET, 0.0)
    print(f"even just holding it still (a = 0) needs {f_hold:.2f} N > {fmax:.1f} N")
    a_ok = 2 * MU_WET * fmax / M_MILK - G
    print(f"largest acceleration with Fn = Fn_max: a = 2 mu Fn / m - g = {a_ok:.2f} m/s^2 (negative -> impossible)")
    mu_needed = M_MILK * (G + a_y) / (2 * fmax)
    print(f"friction needed to make the corridor non-empty again: mu >= {mu_needed:.3f}")

    print("\n=== E15 payload torques at the E6 grasp pose (base at 0.55 m) ===")
    xb = 0.55
    q = ik(xb, MILK_POS, phi=0.0, elbow_up=True)
    J = jacobian(q)
    f_ext = np.array([0.0, -M_MILK * G, 0.0])
    dtau = -J.T @ f_ext
    g_q = gravity_torques(q)
    pts = joint_positions(xb, q)
    tcp_x = pts[3][0]
    print(f"q = ({math.degrees(q[0]):.2f}, {math.degrees(q[1]):.2f}, {math.degrees(q[2]):.2f}) deg")
    print("f_ext =", f_ext.round(3), "N")
    for name, p, t in zip(["shoulder", "elbow", "wrist"], pts[:3], dtau):
        print(f"delta tau {name:8s} = {t:6.3f} Nm   (lever arm x_tcp - x_joint = {tcp_x - p[0]:.3f} m, times m g)")
    print("arm's own gravity torques g(q) =", g_q.round(3), "Nm")
    print("total holding torques tau_hold = g(q) - J^T f_ext =", (g_q + dtau).round(3), "Nm")


if __name__ == "__main__":
    main()
