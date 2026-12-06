"""Pictures for the answers (saved into media/).

 - 2D side views like the sheet: E6 grasp pose, E8 singular pose, E8 after moving the base
 - one 3D view of the URDF model (robot + table + carton) in the E6 pose

    python code/draw_robot.py
"""
import math
import os
import sys

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "..", "media")
sys.path.insert(0, HERE)

from robot_params import BASE_W, BASE_H, R_WHEEL, H_TABLE, X_TABLE, MILK_W, MILK_H, MILK_POS
from kinematics import ik, joint_positions, jacobian


def draw_2d(ax, x_base, q, milk=MILK_POS, title="", wheel_angle=0.0, note=""):
    # floor and table
    ax.axhline(0, color="#333", lw=2)
    ax.add_patch(Rectangle((X_TABLE, H_TABLE - 0.04), 0.85, 0.04, color="#b5651d"))
    for lx in (X_TABLE + 0.06, X_TABLE + 0.85 - 0.11):
        ax.add_patch(Rectangle((lx, 0), 0.05, H_TABLE - 0.04, color="#8b4513"))
    # carton
    ax.add_patch(Rectangle((milk[0] - MILK_W / 2, milk[1] - MILK_H / 2), MILK_W, MILK_H,
                           fc="#fff59d", ec="#b8860b", lw=1.5))
    # base + wheels (the white mark shows how far the wheel has turned)
    ax.add_patch(Rectangle((x_base - BASE_W / 2, 2 * R_WHEEL), BASE_W, BASE_H, fc="#5b8def", ec="#1f4fbf"))
    for wx in (x_base - BASE_W / 2 + R_WHEEL, x_base + BASE_W / 2 - R_WHEEL):
        ax.add_patch(Circle((wx, R_WHEEL), R_WHEEL, fc="#1c2333"))
        ax.plot([wx, wx + 0.07 * math.sin(wheel_angle)], [R_WHEEL, R_WHEEL + 0.07 * math.cos(wheel_angle)],
                color="white", lw=2)
    # arm
    pts = joint_positions(x_base, q)
    xs, ys = zip(*pts)
    ax.plot(xs[:3], ys[:3], "-", color="#4a5568", lw=5, solid_capstyle="round")
    ax.plot(xs[2:], ys[2:], "-", color="#d62728", lw=4)
    ax.plot(xs[:3], ys[:3], "o", color="orange", mec="k", ms=8)
    ax.plot(xs[3], ys[3], "o", color="red", ms=6)
    ax.set_xlim(-0.1, 2.2)
    ax.set_ylim(-0.05, 1.25)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=10)
    q_txt = ", ".join(f"{math.degrees(a):.1f}" for a in q)
    ax.text(0.0, 1.15, f"x_base = {x_base:.3f} m\nq = ({q_txt}) deg\ndet J = {np.linalg.det(jacobian(q)):.3f}  {note}",
            fontsize=8.5, va="top")


def draw_3d_urdf(filename):
    import yourdfpy
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    sys.path.insert(0, HERE)
    from validate_urdf import build_urdf

    robot = yourdfpy.URDF.load(build_urdf("system.xacro", "system.urdf"))
    q = ik(0.55, MILK_POS)
    robot.update_cfg({"base_x_joint": 0.55, "shoulder_joint": q[0], "elbow_joint": q[1],
                      "wrist_joint": q[2], "upper_finger_joint": 0.04})
    scene = robot.scene
    tris, cols = [], []
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]
        link = scene.graph.transforms.parents.get(node, "")
        mesh = scene.geometry[gname].copy()
        mesh.apply_transform(T)
        c = np.array(mesh.visual.main_color) / 255.0
        if link == "floor":
            c[3] = 0.35
        tris.extend(mesh.triangles)
        cols.extend([c] * len(mesh.triangles))
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection(tris, facecolors=cols, edgecolors=(0, 0, 0, 0.05), linewidths=0.2))
    tcp = robot.get_transform("tcp_link", "world")[:3, 3]
    ax.scatter(*tcp, color="red", s=30, depthshade=False)
    ax.set_xlim(-0.1, 2.2); ax.set_ylim(-0.6, 0.6); ax.set_zlim(0, 1.2)
    ax.set_box_aspect((2.3, 1.2, 1.2))
    ax.view_init(18, -65)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z (= y of the sheet)")
    ax.set_title(f"URDF model (system.urdf) in the E6 grasp pose - TCP at ({tcp[0]:.2f}, {tcp[2]:.2f})")
    plt.tight_layout()
    plt.savefig(os.path.join(MEDIA, filename), dpi=130)
    return fig


def main(show=False):
    os.makedirs(MEDIA, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(9, 13))
    q6 = ik(0.55, MILK_POS)
    draw_2d(axes[0], 0.55, q6, title="E6: base at 0.55 m, elbow-up grasp, gripper horizontal",
            wheel_angle=(0.55 - 0.30) / R_WHEEL)

    far = (1.67, 0.45)
    draw_2d(axes[1], 0.30, (0.0, 0.0, 0.0), milk=far,
            title="E8: carton at (1.67, 0.45), base at 0.30 m -> arm fully stretched, still 0.25 m short",
            note="(singular)")

    xb = 0.6145
    q8 = ik(xb, far)
    draw_2d(axes[2], xb, q8, milk=far,
            title="E8: base moved by 0.3145 m (wheels turned 3.14 rad), q2 = -45 deg",
            wheel_angle=(xb - 0.30) / R_WHEEL)
    plt.tight_layout()
    plt.savefig(os.path.join(MEDIA, "poses_2d.png"), dpi=130)

    draw_3d_urdf("urdf_e6_pose_3d.png")
    if show:
        plt.show()
    else:
        plt.close("all")
    print("saved media/poses_2d.png and media/urdf_e6_pose_3d.png")


if __name__ == "__main__":
    main()
