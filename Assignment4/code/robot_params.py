"""All the numbers from the tutorial sheet in one place.

Every other script imports from here, so if a value changes I only have to fix it once.
Units: metres, kilograms, seconds, radians (degrees only for printing).
"""

G = 9.81  # m/s^2

# mobile base
BASE_W = 0.50
BASE_H = 0.25
M_BASE = 25.0
R_WHEEL = 0.10
X_BASE_0 = 0.30

# shoulder pivot, relative to (x_base, 0)
SHOULDER_DX = 0.15
SHOULDER_DY = 0.45

# arm (lengths and masses)
L1, M1 = 0.45, 3.0   # upper arm
L2, M2 = 0.40, 2.0   # forearm
LG, MG = 0.12, 0.5   # claw gripper (wrist -> TCP)

M_TOTAL = M_BASE + M1 + M2 + MG   # 30.5 kg, everything the wheels have to push

# table and milk carton
H_TABLE = 0.72
X_TABLE = 1.25
MILK_W = 0.08
MILK_H = 0.20
M_MILK = 1.06
MILK_POS = (1.48, 0.82)

# grasp / contact properties (Part 4)
MU_DRY = 0.35
MU_WET = 0.18
K_OBJ = 800.0        # N/m per side wall
DD_MAX = 0.030       # m, indentation where the carton dents
