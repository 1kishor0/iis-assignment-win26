"""Part 3 (E9-E11): simplified dynamics  M(q) q_dd + g(q) = tau
(no Coriolis/centrifugal, no friction). Masses of the links are point masses at their far end.

    python code/dynamics.py
"""
import math
import numpy as np

from robot_params import G, L1, L2, LG, M1, M2, MG, M_TOTAL, R_WHEEL


# ---------------------------------------------------------------- E9
def wheel_torque(acc, mass=M_TOTAL, r=R_WHEEL):
    """F = m * a  (gravity does nothing along the floor), tau_w = F * r_w"""
    force = mass * acc
    return force, force * r


# ---------------------------------------------------------------- E10
def gravity_torques(q):
    """gravity-holding torques for point masses at the link ends.
    Each motor has to hold every mass that comes after it, times its horizontal lever arm."""
    q1, q2, q3 = q
    # x positions of the three point masses, measured from the shoulder
    x_m1 = L1 * math.cos(q1)
    x_m2 = x_m1 + L2 * math.cos(q1 + q2)
    x_mg = x_m2 + LG * math.cos(q1 + q2 + q3)
    # elbow / wrist positions (also from the shoulder)
    x_elbow, x_wrist = x_m1, x_m2

    tau1 = G * (M1 * x_m1 + M2 * x_m2 + MG * x_mg)
    tau2 = G * (M2 * (x_m2 - x_elbow) + MG * (x_mg - x_elbow))
    tau3 = G * (MG * (x_mg - x_wrist))
    return np.array([tau1, tau2, tau3])


# ---------------------------------------------------------------- E11
def elbow_inertia():
    """diagonal approximation I22 = m2 L2^2 + mg (L2 + Lg)^2 (exact for point masses when q3 = 0)"""
    return M2 * L2 ** 2 + MG * (L2 + LG) ** 2


def main():
    print("=== E9 mobile base ===")
    acc = 0.8
    F, tau_w = wheel_torque(acc)
    print(f"m_total = {M_TOTAL} kg, a = {acc} m/s^2")
    print(f"F_wheel = m a = {F:.2f} N")
    print(f"tau_w = F r_w = {tau_w:.3f} Nm in total  (= {tau_w / 2:.3f} Nm per wheel if two wheels drive)")

    print("\n=== E10 static gravity torques at q = (0, 0, 0) ===")
    tg = gravity_torques((0, 0, 0))
    for name, t in zip(["shoulder", "elbow", "wrist"], tg):
        print(f"tau_g {name:8s} = {t:7.3f} Nm")
    print("by hand: tau_g1 = g (m1 L1 + m2 (L1+L2) + mg (L1+L2+Lg)) =",
          f"{G * (M1 * L1 + M2 * (L1 + L2) + MG * (L1 + L2 + LG)):.3f}")

    print("\n=== E11 elbow torque while lifting ===")
    I22 = elbow_inertia()
    qdd2 = 1.5
    tau2 = I22 * qdd2 + tg[1]
    print(f"I22 = {M2} * {L2}^2 + {MG} * ({L2} + {LG})^2 = {I22:.4f} kg m^2")
    print(f"I22 * q2_dd = {I22 * qdd2:.4f} Nm")
    print(f"tau_2 = {I22 * qdd2:.4f} + {tg[1]:.4f} = {tau2:.4f} Nm")
    print(f"-> the acceleration only adds {100 * I22 * qdd2 / tau2:.1f} % on top of holding the arm against gravity")


if __name__ == "__main__":
    main()
