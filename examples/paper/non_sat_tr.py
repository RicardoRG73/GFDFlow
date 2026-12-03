"""Transient Unsaturated Groundwater Flow (Richards Equation) in a Five-Layer Dam.

This module solves the 2D transient (non-stationary) unsaturated seepage problem
for the five-layered embankment dam with central clay core and foundation
described in Section 4.2.3 (Table 2) of Chávez-Negrete et al. (2023/2024), using
the Generalized Finite Difference Method (GFDM).

Governing Equation
------------------
Within each isotropic material subdomain :math:`\\Omega_i`, the transient
unsaturated flow is governed by the Richards equation:

.. math::
    \\frac{\\partial \\Phi(\\psi)}{\\partial t}
    = \\nabla \\cdot \\left( K(\\psi) \\nabla h \\right),
    \\qquad \\psi = h - y,
    \\qquad K(\\psi) = k_i \\, k_r(s)

where :math:`h(x, y, t)` is the total hydraulic head (m), :math:`\\psi` is the
pressure head (m), :math:`s = \\max(-\\gamma_w \\psi,\\, 0)` is the matric
suction (kPa), :math:`\\Phi(\\psi)` is the water storage density (saturated
elastic storage :math:`S_s \\psi` for :math:`\\psi \\ge 0` and capillary water
content :math:`\\theta(\\psi)` for :math:`\\psi < 0`), :math:`k_i` is the
isotropic saturated hydraulic conductivity (m/s), and :math:`k_r(s) \\in (0, 1]`
is the van Genuchten–Mualem relative conductivity (Eqs. 16–17):

.. math::
    \\theta_w(s) = \\left[ 1 + (\\alpha s)^n \\right]^{-m}, \\qquad
    k_r(\\theta_w) = \\sqrt{\\theta_w} \\left[ 1 - \\left(1 - \\theta_w^{1/m}\\right)^m \\right]^2

with :math:`m = 1 - 1/n`. In expanded strong form:

.. math::
    S(\\psi) \\frac{\\partial h}{\\partial t}
    = K(\\psi) \\left( \\nabla^2 h + \\nabla(\\ln k_r) \\cdot \\nabla h \\right)

Material Properties
-------------------
- **Rockfill shells** (upstream and downstream): :math:`k_{\\text{rock}} = 10^{-4}\\text{ m/s}`
- **Clay core & cutoff wall**: :math:`k_{\\text{clay}} = 10^{-6}\\text{ m/s}`
- **Soil foundation**: :math:`k_{\\text{foundation}} = 10^{-4}\\text{ m/s}`
- **Van Genuchten–Mualem parameters** (Table 2): :math:`\\theta_{\\text{sat}} = 0.5`,
  :math:`\\alpha = 1/50\\text{ kPa}^{-1}`, :math:`n = 1.4`.

Boundary & Interface Conditions
-------------------------------
- **Upstream submerged face & left foundation wall**: Dirichlet, :math:`h = 8.0\\text{ m}`
- **Downstream underdrain & ground surface**: Dirichlet, :math:`h = 0.0\\text{ m}`
- **Bedrock base & dry dam slopes/crest**: Homogeneous Neumann, :math:`\\partial h / \\partial n = 0`
- **Internal interfaces** (``interface_a`` to ``interface_f``): Continuous head and
  normal Darcy flux balance (:math:`K_0(\\psi) \\partial h / \\partial n + K_1(\\psi) \\partial h / \\partial n = 0`)
- **Triple junctions** (``tj1`` at ``[20, 0]`` and ``tj2`` at ``[30, 0]``):
  Three-wedge angular flux equilibrium across converging material interfaces.

Inputs
------
- ``examples/paper/mesh_data.json`` : Precomputed mesh coordinates, connectivity,
  boundary/interface node groups, outward normals, support stencils, and ``M_pinv``.

References
----------
- Chávez-Negrete, C., Domínguez-Mota, F. J., & Román-Gutiérrez, R. (2023/2024).
  "Interface formulation for generalized finite difference method for solving
  groundwater flow." *Computers and Geotechnics*, Vol. 166, 105990.
  DOI: 10.1016/j.compgeo.2023.105990 (indexed under 2023 in some databases
  and published in Vol. 166 in 2024).
"""

# ==============================================================================
# 1. Imports and Plot Configuration
# ==============================================================================
import json

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import spsolve

from GFDFlow.GFDM import GFDMI_2D_problem
from GFDFlow.visualization import plot_phreatic_surface

plt.style.use(["seaborn-v0_8-paper"])
plt.rcParams["figure.autolayout"] = True

# ==============================================================================
# 2. Load Precomputed Mesh Data and GFDM Stencils (from mesh.py)
# ==============================================================================
mesh_path = "examples/paper/mesh_data.json"
with open(mesh_path, "r") as f:
    mesh_data = json.load(f)

coords = np.array(mesh_data["coords"])
triangles = np.array(mesh_data["triangles"])
normal_vecs = np.array(mesh_data["normal_vecs"]).copy()
normal_vecs[11] = np.array([1.0, -1.0]) / np.sqrt(2.0)

# Outer boundary node groups
left_nodes = np.array(mesh_data["left_nodes"])
right_nodes = np.array(mesh_data["right_nodes"])
bottom_nodes = np.array(mesh_data["bottom_nodes"])
top_nodes = np.array(mesh_data["top_nodes"])

# Internal two-material interface node groups
ia_nodes = np.array(mesh_data["interface_a_nodes"])
ib_nodes = np.array(mesh_data["interface_b_nodes"])
ic_nodes = np.array(mesh_data["interface_c_nodes"])
id_nodes = np.array(mesh_data["interface_d_nodes"])
ie_nodes = np.array(mesh_data["interface_e_nodes"])
if_nodes = np.array(mesh_data["interface_f_nodes"])

# Strictly interior material subdomain node groups
rock_nodes = np.array(mesh_data["rock_nodes"])
clay_nodes = np.array(mesh_data["clay_nodes"])
foundation_nodes = np.array(mesh_data["foundation_nodes"])

# Triple-junction singularity nodes at coordinates (20, 0) and (30, 0)
tj1 = int(mesh_data["tj1"][0])
tj2 = int(mesh_data["tj2"][0])

# Convert JSON string keys back to integer node indices
support_stencils = {int(k): np.array(v) for k, v in mesh_data["support_stencils"].items()}
M_pinv = {int(k): np.array(v) for k, v in mesh_data["M_pinv"].items()}

# ==============================================================================
# 3. Problem Parameters & Constitutive Constants
# ==============================================================================
SECONDS_PER_DAY = 86_400.0

# Saturated hydraulic conductivities from Table 2 of Chavez et al. (2023/2024)
k_rock = 1e-4        # Rockfill shells: 0.0001 m/s
k_clay = 1e-6        # Clay core & cutoff: 1e-06 m/s
k_foundation = 1e-4  # Soil foundation: 0.0001 m/s

# Saturated elastic specific storage S_s (m^-1), active for psi >= 0
s_s_rock = 1e-4
s_s_clay = 1e-3
s_s_foundation = 1e-4

# Boundary and source values
h_left = 8.0               # Upstream reservoir total head (m)
h_right = 0.0              # Downstream drain total head (m)
h_neumann_zero = 0.0       # Impermeable / zero-flux boundary
h_source = 0.0             # Volumetric source term
h_interface_source = 0.0   # Interface flux jump

# Van Genuchten-Mualem unsaturated soil parameters (Table 2 & Eqs. 16-17)
gamma_w = 9.81                  # Unit weight of water (kN/m^3 == kPa/m)
theta_s = 0.50                  # Saturated water content (Table 2: theta_sat = 0.5)
theta_r = 0.0                   # Residual water content (implicit in Eq. 17)
alpha_kpa = 1.0 / 50.0          # Inverse air-entry suction (Table 2: 1/50 kPa^-1)
alpha_m = alpha_kpa * gamma_w   # Inverse air-entry suction converted to m^-1
n_vg = 1.4                      # Pore-size distribution exponent (Table 2: n = 1.4)
m_vg = 1.0 - 1.0 / n_vg         # Standard van Genuchten-Mualem m = 1 - 1/n
ell_mualem = 0.5                # Mualem exponent (Eq. 16: sqrt(theta_w))
kr_min = 1e-8                   # Numerical floor preventing singular dry stencils
floor_ratio = 1e-4              # Ratio S_floor / C_max for unsaturated storage floor

# ==============================================================================
# 4. GFDM Problem Assembly (Saturated Spatial Baseline)
# ==============================================================================
# Second-order PDE operator coefficients [A, B, C, D, E, F] -> u_xx + u_yy = 0
L = np.array([0, 0, 0, 1, 0, 1])

# Initialize GFDM problem with precomputed stencils and pseudo-inverses
problem = GFDMI_2D_problem(
    coords,
    triangles,
    normal_vecs,
    L,
    lambda p: h_source,
    M_pinv=M_pinv,
    support_stencils=support_stencils,
)

# Material conductivities
k_rock_fn = lambda p: k_rock
k_clay_fn = lambda p: k_clay
k_found_fn = lambda p: k_foundation
iface_src_fn = lambda p: h_interface_source

problem.material("rock", k_rock_fn, rock_nodes)
problem.material("clay", k_clay_fn, clay_nodes)
problem.material("foundation", k_found_fn, foundation_nodes)

# Outer boundary conditions
problem.dirichlet_boundary("left", left_nodes, lambda p: h_left)
problem.dirichlet_boundary("right", right_nodes, lambda p: h_right)
problem.neumann_boundary("bottom", k_found_fn, bottom_nodes, lambda p: h_neumann_zero)
problem.neumann_boundary("top", k_rock_fn, top_nodes, lambda p: h_neumann_zero)

# Internal two-material interfaces with continuous normal flux balance
# Note: Outward normal_vecs point foundation->clay on interface_d,
# clay->foundation on interface_e, and rock->clay on interface_f.
problem.interface("interface_a", k_rock_fn, k_found_fn, ia_nodes, None, iface_src_fn, None, rock_nodes, foundation_nodes)
problem.interface("interface_b", k_rock_fn, k_found_fn, ib_nodes, None, iface_src_fn, None, rock_nodes, foundation_nodes)
problem.interface("interface_c", k_clay_fn, k_rock_fn, ic_nodes, None, iface_src_fn, None, clay_nodes, rock_nodes)
problem.interface("interface_d", k_found_fn, k_clay_fn, id_nodes, None, iface_src_fn, None, foundation_nodes, clay_nodes)
problem.interface("interface_e", k_clay_fn, k_found_fn, ie_nodes, None, iface_src_fn, None, clay_nodes, foundation_nodes)
problem.interface("interface_f", k_rock_fn, k_clay_fn, if_nodes, None, iface_src_fn, None, rock_nodes, clay_nodes)

# Triple-junction multi-wedge angular flux intersections
# Node 1 at (20, 0): interfaces A, D, C meeting rockfill, clay, and foundation
problem.intersection("inters_1", tj1, "interface_a", "interface_d", "foundation", iface_src_fn)
problem.intersection("inters_2", tj1, "interface_d", "interface_c", "clay", iface_src_fn)
problem.intersection("inters_3", tj1, "interface_c", "interface_a", "rock", iface_src_fn)

# Node 2 at (30, 0): interfaces B, F, E meeting rockfill, clay, and foundation
problem.intersection("inters_4", tj2, "interface_b", "interface_f", "rock", iface_src_fn)
problem.intersection("inters_5", tj2, "interface_e", "interface_f", "clay", iface_src_fn)
problem.intersection("inters_6", tj2, "interface_e", "interface_b", "foundation", iface_src_fn)

# Assemble saturated potential system D2 * h = F2
D2, F2 = problem.continuous_discretization()


# ==============================================================================
# 5. Constitutive Model & Richards Spatial Operator
# ==============================================================================
# Analytical peak moisture capacity C_max and unsaturated storage floor
_u_peak = m_vg
_c_max_num = alpha_m * m_vg * n_vg * (theta_s - theta_r) * (_u_peak ** (1.0 - 1.0 / n_vg))
_c_max_den = (1.0 + _u_peak) ** (m_vg + 1.0)
c_max = float(_c_max_num / _c_max_den)
s_floor = floor_ratio * c_max


def _van_genuchten_kr(
    psi: float | np.ndarray,
    alpha: float = alpha_m,
    n: float = n_vg,
    m: float = m_vg,
    ell: float = ell_mualem,
    kr_floor: float = kr_min,
) -> np.ndarray:
    """Evaluate van Genuchten-Mualem relative hydraulic conductivity :math:`k_r(\\psi)`."""
    psi_arr = np.asarray(psi, dtype=np.float64)
    kr = np.ones_like(psi_arr)
    unsat = psi_arr < 0.0
    if np.any(unsat):
        se = (1.0 + (alpha * (-psi_arr[unsat])) ** n) ** (-m)
        bracket = 1.0 - (1.0 - se ** (1.0 / m)) ** m
        kr[unsat] = np.maximum((se ** ell) * (bracket ** 2), kr_floor)
    return kr


def volumetric_water_content(psi: float | np.ndarray) -> np.ndarray:
    """Evaluate van Genuchten volumetric water content :math:`\\theta(\\psi)`."""
    psi_arr = np.asarray(psi, dtype=np.float64)
    se = np.ones_like(psi_arr)
    unsat = psi_arr < 0.0
    if np.any(unsat):
        se[unsat] = (1.0 + (alpha_m * (-psi_arr[unsat])) ** n_vg) ** (-m_vg)
    return theta_r + (theta_s - theta_r) * se


def specific_moisture_capacity(psi: float | np.ndarray) -> np.ndarray:
    """Evaluate analytical retention curve slope :math:`C(\\psi) = d\\theta / d\\psi` (:math:`\\text{m}^{-1}`)."""
    psi_arr = np.asarray(psi, dtype=np.float64)
    cap = np.zeros_like(psi_arr)
    unsat = psi_arr < 0.0
    if np.any(unsat):
        ap = alpha_m * (-psi_arr[unsat])
        num = alpha_m * m_vg * n_vg * (theta_s - theta_r) * (ap ** (n_vg - 1.0))
        den = (1.0 + ap ** n_vg) ** (m_vg + 1.0)
        cap[unsat] = num / den
    return cap


n_nodes = coords.shape[0]
s_s_nodal = np.full(n_nodes, s_s_rock, dtype=np.float64)
s_s_nodal[foundation_nodes] = s_s_foundation
s_s_nodal[bottom_nodes] = s_s_foundation
s_s_nodal[clay_nodes] = s_s_clay
for _clay_if in (ic_nodes, id_nodes, ie_nodes, if_nodes):
    s_s_nodal[_clay_if] = s_s_clay
s_s_nodal[tj1] = s_s_clay
s_s_nodal[tj2] = s_s_clay
_clay_crest = top_nodes[(coords[top_nodes, 0] >= 23.0) & (coords[top_nodes, 0] <= 27.0)]
_clay_base = bottom_nodes[(coords[bottom_nodes, 0] >= 24.0) & (coords[bottom_nodes, 0] <= 26.0)]
s_s_nodal[_clay_crest] = s_s_clay
s_s_nodal[_clay_base] = s_s_clay


def storage_capacity(psi: np.ndarray) -> np.ndarray:
    """Evaluate continuous Richards storage capacity :math:`S(\\psi) = C(\\psi) + S_e(\\psi) S_s + S_{\\text{floor}}` (:math:`\\text{m}^{-1}`)."""
    se = volumetric_water_content(psi) / theta_s
    return specific_moisture_capacity(psi) + se * s_s_nodal + s_floor


def build_ghost_op(
    center: int,
    support: np.ndarray,
    normal: np.ndarray,
    k_sat: float,
    coords: np.ndarray,
    flux_scaled: bool,
) -> dict:
    """Precompute 2nd-order augmented and 1st-order linear star pseudo-inverses."""
    dx = coords[support, 0] - coords[center, 0]
    dy = coords[support, 1] - coords[center, 1]
    dists = np.hypot(dx, dy)
    nonzero = dists > 1e-12
    mean_h = float(np.mean(dists[nonzero])) if np.any(nonzero) else 0.5

    gx, gy = normal * mean_h
    aug_dx = np.insert(dx, 0, gx)
    aug_dy = np.insert(dy, 0, gy)

    m_aug = np.vstack((np.ones_like(aug_dx), aug_dx, aug_dy, aug_dx ** 2, aug_dx * aug_dy, aug_dy ** 2))
    m_lin = np.vstack((np.ones_like(dx), dx, dy))
    mp_aug = np.linalg.pinv(m_aug)
    return {
        "center": int(center),
        "support": support,
        "normal": normal,
        "k_sat": k_sat,
        "mp_aug": mp_aug,
        "mp_lin": np.linalg.pinv(m_lin),
        "g_lap": 2.0 * (mp_aug[:, 3] + mp_aug[:, 5]),
        "gn_unit": mp_aug[:, 1] * normal[0] + mp_aug[:, 2] * normal[1],
        "flux_scaled": flux_scaled,
    }


def outward_wedge_normal(
    center: int,
    support: np.ndarray,
    coords: np.ndarray,
) -> np.ndarray:
    """Compute unit outward bisector normal pointing away from a material wedge."""
    vecs = coords[support] - coords[center]
    norms = np.linalg.norm(vecs, axis=1)
    unit_vecs = vecs[norms > 1e-10] / norms[norms > 1e-10, None]
    outward = -np.mean(unit_vecs, axis=0)
    return outward / np.linalg.norm(outward)


ghost_ops = []

# 1. Outer Neumann boundaries (dh/dn = 0)
for b_nodes, default_ks in ((bottom_nodes, k_foundation), (top_nodes, k_rock)):
    for i in b_nodes:
        is_clay_cap = 23.0 < coords[i, 0] < 27.0 and abs(coords[i, 1]) > 3.9
        ks_i = k_clay if is_clay_cap else default_ks
        ghost_ops.append(build_ghost_op(int(i), support_stencils[int(i)], normal_vecs[int(i)], ks_i, coords, False))

# 2. Six two-material interfaces (flux-continuous)
interf_specs = [
    ("ia", k_rock, k_foundation, ia_nodes, rock_nodes, foundation_nodes),
    ("ib", k_rock, k_foundation, ib_nodes, rock_nodes, foundation_nodes),
    ("ic", k_clay, k_rock, ic_nodes, clay_nodes, rock_nodes),
    ("id", k_foundation, k_clay, id_nodes, foundation_nodes, clay_nodes),
    ("ie", k_clay, k_foundation, ie_nodes, clay_nodes, foundation_nodes),
    ("if", k_rock, k_clay, if_nodes, rock_nodes, clay_nodes),
]
interf_map = {name: nodes for name, _, _, nodes, _, _ in interf_specs}

for _, ks0, ks1, b_nodes, m0, m1 in interf_specs:
    for i in b_nodes:
        ni = normal_vecs[int(i)]
        for side_ks, other_m, sgn in ((ks0, m1, 1.0), (ks1, m0, -1.0)):
            other_all = other_m
            if i in (5, 6):
                other_b = top_nodes[(coords[top_nodes, 0] < 23.0) | (coords[top_nodes, 0] > 27.0)] if side_ks == k_clay else top_nodes[(coords[top_nodes, 0] >= 23.0) & (coords[top_nodes, 0] <= 27.0)]
                other_all = np.union1d(other_m, other_b)
            elif i in (9, 10):
                other_b = bottom_nodes[(coords[bottom_nodes, 0] < 24.0) | (coords[bottom_nodes, 0] > 26.0)] if side_ks == k_clay else bottom_nodes[(coords[bottom_nodes, 0] >= 24.0) & (coords[bottom_nodes, 0] <= 26.0)]
                other_all = np.union1d(other_m, other_b)
            sub_stencil = np.setdiff1d(support_stencils[int(i)], other_all)
            ghost_ops.append(build_ghost_op(int(i), sub_stencil, sgn * ni, side_ks, coords, True))

# 3. Triple junctions at (20, 0) and (30, 0)
tj_specs = [
    (tj1, "ia", "id", foundation_nodes, k_foundation),
    (tj1, "id", "ic", clay_nodes, k_clay),
    (tj1, "ic", "ia", rock_nodes, k_rock),
    (tj2, "ib", "if", rock_nodes, k_rock),
    (tj2, "ie", "if", clay_nodes, k_clay),
    (tj2, "ie", "ib", foundation_nodes, k_foundation),
]
for cnode, b_left, b_right, m_nodes, ks_w in tj_specs:
    allowed = np.union1d(np.union1d(interf_map[b_left], interf_map[b_right]), np.union1d(m_nodes, [cnode]))
    sub_stencil = np.intersect1d(support_stencils[cnode], allowed)
    nw = outward_wedge_normal(cnode, sub_stencil, coords)
    ghost_ops.append(build_ghost_op(cnode, sub_stencil, nw, ks_w, coords, True))

# Effective geometric half-width scaling on flux-scaled interface & triple-junction rows
sigma_row = np.ones(n_nodes, dtype=np.float64)
_interf_accum = np.zeros(n_nodes, dtype=np.float64)
for op in ghost_ops:
    if op["flux_scaled"]:
        _g0 = op["g_lap"][0]
        _gn0 = op["gn_unit"][0]
        _interf_accum[op["center"]] += abs(float(_gn0 / _g0))
_has_interf = _interf_accum > 0.0
sigma_row[_has_interf] = _interf_accum[_has_interf]

# Precompute constant interior star operators and sparse matrix topology
interior_ops = []
row_chunks, col_chunks = [], []

for ks, nodes in ((k_rock, rock_nodes), (k_clay, clay_nodes), (k_foundation, foundation_nodes)):
    for i in nodes:
        idx = int(i)
        st = support_stencils[idx]
        mp = M_pinv[idx]
        interior_ops.append((idx, ks, st, mp[:, 1], mp[:, 2], 2.0 * (mp[:, 3] + mp[:, 5])))
        row_chunks.append(np.full(st.shape[0], idx, dtype=np.int_))
        col_chunks.append(st)

for op in ghost_ops:
    row_chunks.append(np.full(op["support"].shape[0], op["center"], dtype=np.int_))
    col_chunks.append(op["support"])

dirichlet_nodes = np.union1d(left_nodes, right_nodes)
row_chunks.append(dirichlet_nodes)
col_chunks.append(dirichlet_nodes)

all_rows = np.concatenate(row_chunks)
all_cols = np.concatenate(col_chunks)
dir_zero_mask = np.isin(all_rows, dirichlet_nodes)
dir_zero_mask[-dirichlet_nodes.shape[0]:] = False

rhs_template = np.zeros(n_nodes, dtype=np.float64)
rhs_template[left_nodes] = h_left
rhs_template[right_nodes] = h_right


def assemble_richards_system(kr_nodal: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
    """Assemble linearized sparse GFDM system K(h^m) * h = F for Richards equation."""
    ln_kr = np.log(kr_nodal)
    val_chunks = []

    for idx, ks, st, mp_x, mp_y, lap_w in interior_ops:
        dlnk_dx = float(ln_kr[st] @ mp_x)
        dlnk_dy = float(ln_kr[st] @ mp_y)
        weights = ks * kr_nodal[idx] * (mp_x * dlnk_dx + mp_y * dlnk_dy + lap_w)
        val_chunks.append(weights)

    for op in ghost_ops:
        st = op["support"]
        k_i = op["k_sat"] * kr_nodal[op["center"]]
        dlnk_dx = float(ln_kr[st] @ op["mp_lin"][:, 1])
        dlnk_dy = float(ln_kr[st] @ op["mp_lin"][:, 2])
        g_full = k_i * (op["mp_aug"][:, 1] * dlnk_dx + op["mp_aug"][:, 2] * dlnk_dy + op["g_lap"])
        gn_full = k_i * op["gn_unit"]
        gg = g_full[0] / gn_full[0]
        weights = (g_full[1:] / gg - gn_full[1:]) if op["flux_scaled"] else (g_full[1:] - gg * gn_full[1:])
        val_chunks.append(weights)

    val_chunks.append(np.ones(dirichlet_nodes.shape[0], dtype=np.float64))
    vals = np.concatenate(val_chunks)
    vals[dir_zero_mask] = 0.0

    k_mat = sp.coo_matrix((vals, (all_rows, all_cols)), shape=(n_nodes, n_nodes)).tocsr()
    k_mat.eliminate_zeros()
    return k_mat, rhs_template


# ==============================================================================
# 6. Stationary Picard Baseline & Transient solve_ivp Solution
# ==============================================================================
# 6A. Stationary Richards baseline via Picard iteration
tol_head = 1e-6
tol_residual = 1e-9
max_iter = 100
initial_omega = 0.8

h_potential = np.asarray(spsolve(D2, F2), dtype=np.float64)
h_steady = h_potential.copy()

h_scale = max(float(coords[:, 1].max() - coords[:, 1].min()), abs(h_left - h_right))
ladder = [initial_omega, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]
rung = 0
best_diff = float("inf")
stalled_sweeps = 0
record_low_streak = 0
step_up_threshold = 10

for it in range(1, max_iter + 1):
    kr_m = _van_genuchten_kr(h_steady - coords[:, 1])
    K_mat, rhs = assemble_richards_system(kr_m)
    nl_res = float(np.max(np.abs(K_mat @ h_steady - rhs)))
    h_star = np.asarray(spsolve(K_mat, rhs), dtype=np.float64)
    raw_diff = float(np.max(np.abs(h_star - h_steady)))

    if raw_diff < best_diff * (1.0 - 1e-12):
        best_diff = raw_diff
        stalled_sweeps = 0
        record_low_streak += 1
        if record_low_streak >= step_up_threshold and rung > 0:
            rung -= 1
            record_low_streak = 0
            step_up_threshold *= 2
    else:
        stalled_sweeps += 1
        record_low_streak = 0
        if stalled_sweeps >= 5 and rung < len(ladder) - 1:
            rung += 1
            stalled_sweeps = 0

    omega = ladder[rung]
    h_next = h_steady + omega * (h_star - h_steady)
    step_diff = float(np.max(np.abs(h_next - h_steady)))
    h_steady = h_next

    if raw_diff <= tol_head * h_scale and nl_res <= tol_residual:
        print(f"Steady Picard converged in {it} iterations (step_diff={step_diff:.3e} m, res={nl_res:.3e}).")
        break
else:
    print(f"Steady Picard reached max_iter={max_iter} (res={nl_res:.3e}).")

# 6B. Transient Richards integration via solve_ivp (Method of Lines + BDF)
U0 = np.zeros(n_nodes, dtype=np.float64)
U0[left_nodes] = h_left
U0[right_nodes] = h_right

# Precompute Jacobian sparsity structure with Dirichlet rows decoupled
_K_pat, _ = assemble_richards_system(np.ones(n_nodes, dtype=np.float64))
_K_lil = _K_pat.tolil()
_K_lil[dirichlet_nodes, :] = 0.0
jac_sparsity = (_K_lil.tocsr() != 0).astype(int)

# Pre-assemble vectorized sparse operators for fast residual evaluation in ode_rhs
_int_idx = np.array([op[0] for op in interior_ops], dtype=np.int_)
_int_ks = np.array([op[1] for op in interior_ops], dtype=np.float64)
_r_int = np.concatenate([np.full(op[2].shape[0], k, dtype=np.int_) for k, op in enumerate(interior_ops)])
_c_int = np.concatenate([op[2] for op in interior_ops])
_Dx_int = sp.coo_matrix((np.concatenate([op[3] for op in interior_ops]), (_r_int, _c_int)), shape=(len(interior_ops), n_nodes)).tocsr()
_Dy_int = sp.coo_matrix((np.concatenate([op[4] for op in interior_ops]), (_r_int, _c_int)), shape=(len(interior_ops), n_nodes)).tocsr()
_Lap_int = sp.coo_matrix((np.concatenate([op[5] for op in interior_ops]), (_r_int, _c_int)), shape=(len(interior_ops), n_nodes)).tocsr()

_gh_center = np.array([op["center"] for op in ghost_ops], dtype=np.int_)
_gh_ks = np.array([op["k_sat"] for op in ghost_ops], dtype=np.float64)
_gh_flux = np.array([op["flux_scaled"] for op in ghost_ops], dtype=bool)
_gh_ax0 = np.array([op["mp_aug"][0, 1] for op in ghost_ops], dtype=np.float64)
_gh_ay0 = np.array([op["mp_aug"][0, 2] for op in ghost_ops], dtype=np.float64)
_gh_glap0 = np.array([op["g_lap"][0] for op in ghost_ops], dtype=np.float64)
_gh_gn0 = np.array([op["gn_unit"][0] for op in ghost_ops], dtype=np.float64)
_r_gh = np.concatenate([np.full(op["support"].shape[0], k, dtype=np.int_) for k, op in enumerate(ghost_ops)])
_c_gh = np.concatenate([op["support"] for op in ghost_ops])
_Gx_lin = sp.coo_matrix((np.concatenate([op["mp_lin"][:, 1] for op in ghost_ops]), (_r_gh, _c_gh)), shape=(len(ghost_ops), n_nodes)).tocsr()
_Gy_lin = sp.coo_matrix((np.concatenate([op["mp_lin"][:, 2] for op in ghost_ops]), (_r_gh, _c_gh)), shape=(len(ghost_ops), n_nodes)).tocsr()
_Gx_aug = sp.coo_matrix((np.concatenate([op["mp_aug"][1:, 1] for op in ghost_ops]), (_r_gh, _c_gh)), shape=(len(ghost_ops), n_nodes)).tocsr()
_Gy_aug = sp.coo_matrix((np.concatenate([op["mp_aug"][1:, 2] for op in ghost_ops]), (_r_gh, _c_gh)), shape=(len(ghost_ops), n_nodes)).tocsr()
_Glap_aug = sp.coo_matrix((np.concatenate([op["g_lap"][1:] for op in ghost_ops]), (_r_gh, _c_gh)), shape=(len(ghost_ops), n_nodes)).tocsr()
_Ggn_aug = sp.coo_matrix((np.concatenate([op["gn_unit"][1:] for op in ghost_ops]), (_r_gh, _c_gh)), shape=(len(ghost_ops), n_nodes)).tocsr()


def eval_richards_residual(h: np.ndarray, kr: np.ndarray) -> np.ndarray:
    """Evaluate spatial residual K(h) * h - F using pre-assembled sparse CSR operators."""
    ln_kr = np.log(kr)
    out = np.zeros(n_nodes, dtype=np.float64)

    dlnk_x = _Dx_int @ ln_kr
    dlnk_y = _Dy_int @ ln_kr
    out[_int_idx] = _int_ks * kr[_int_idx] * (dlnk_x * (_Dx_int @ h) + dlnk_y * (_Dy_int @ h) + (_Lap_int @ h))

    gdlnk_x = _Gx_lin @ ln_kr
    gdlnk_y = _Gy_lin @ ln_kr
    k_g = _gh_ks * kr[_gh_center]
    g0 = k_g * (_gh_ax0 * gdlnk_x + _gh_ay0 * gdlnk_y + _gh_glap0)
    gg = g0 / (k_g * _gh_gn0)
    g_dot_h = k_g * (gdlnk_x * (_Gx_aug @ h) + gdlnk_y * (_Gy_aug @ h) + (_Glap_aug @ h))
    gn_dot_h = k_g * (_Ggn_aug @ h)
    contrib = np.where(_gh_flux, g_dot_h / gg - gn_dot_h, g_dot_h - gg * gn_dot_h)
    np.add.at(out, _gh_center, contrib)
    out[dirichlet_nodes] = 0.0
    return out


def ode_rhs(t: float, h: np.ndarray) -> np.ndarray:
    """Evaluate semi-discrete transient Richards RHS dh/dt = (K(h) h - F) / (sigma * S(psi))."""
    psi = h - coords[:, 1]
    kr = _van_genuchten_kr(psi)
    cap = sigma_row * storage_capacity(psi)
    return eval_richards_residual(h, kr) / cap


t_span = (0.0, 100.0 * SECONDS_PER_DAY)
U_tr = solve_ivp(
    ode_rhs,
    t_span,
    U0,
    method="BDF",
    jac_sparsity=jac_sparsity,
    dense_output=True,
    rtol=1e-4,
    atol=1e-6,
)

u_final = U_tr.y[:, -1]
linf_to_steady = float(np.max(np.abs(u_final - h_steady)))
rmse_to_steady = float(np.sqrt(np.mean((u_final - h_steady) ** 2)))
print(
    f"Transient solve_ivp success={U_tr.success}, steps={U_tr.t.size}, "
    f"h_final=[{u_final.min():.4f}, {u_final.max():.4f}] m, "
    f"L_inf to steady={linf_to_steady:.3e} m, RMSE={rmse_to_steady:.3e} m"
)

# ==============================================================================
# 7. Visualization and Post-Processing
# ==============================================================================
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D

# 7A. Different time snapshots
# ----------------------------
snapshot_days = [0.01, 0.1, 1.0, 5.0, 25.0, 100.0]
levels = np.linspace(0.0, 8.0, 21)

fig_snap, axes_snap = plt.subplots(3, 2, figsize=(10, 5), sharex=True, sharey=True, layout="constrained")
for ax, day in zip(axes_snap.ravel(), snapshot_days):
    u_snap = U_tr.sol(day * SECONDS_PER_DAY)
    tcf = ax.tricontourf(coords[:, 0], coords[:, 1], triangles, np.clip(u_snap, 0.0, 8.0), levels=levels, cmap="inferno")
    ax.tricontour(coords[:, 0], coords[:, 1], triangles, u_snap, levels=levels, colors="k", linewidths=0.4, alpha=0.55)
    plot_phreatic_surface(
        ax,
        coords,
        u_snap,
        triangles=triangles,
        color="#E41A1C",
        linestyle="--",
        linewidths=1.4,
        label="Phreatic surface ($h = y$)",
    )
    ax.set_title(f"$t = {day:g}$ day{'s' if day != 1.0 else ''}")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_aspect("equal")

for ax in axes_snap[-1, :]:
    ax.set_xlabel("Distance (m)")
for ax in axes_snap[:, 0]:
    ax.set_ylabel("Elevation (m)")

cbar_snap = fig_snap.colorbar(tcf, ax=axes_snap, shrink=0.85, pad=0.02)
cbar_snap.set_label("Total head $h$ (m)")
fig_snap.suptitle("Transient Unsaturated Flow Evolution in Five-Layer Dam")
fig_snap.savefig("examples/paper/figures/non_sat_tr_snapshots.png", dpi=300, bbox_inches="tight")

# 7B. Isochrones of phreatic surface vs steady phreatic surface
# -------------------------------------------------------------
fig_iso, ax_iso = plt.subplots(figsize=(10, 3.8), layout="constrained")
ax_iso.triplot(coords[:, 0], coords[:, 1], triangles, color="0.75", linewidth=0.5, zorder=1)

# Plot internal material interfaces as dashed lines
interface_segments = [
    ([3.0, 20.0], [0.0, 0.0]),    # interface_a
    ([30.0, 40.0], [0.0, 0.0]),   # interface_b
    ([23.0, 20.0], [10.0, 0.0]),  # interface_c
    ([20.0, 24.0], [0.0, -4.0]),  # interface_d
    ([30.0, 26.0], [0.0, -4.0]),  # interface_e
    ([27.0, 30.0], [10.0, 0.0]),  # interface_f
]
for xs, ys in interface_segments:
    ax_iso.plot(xs, ys, linestyle="--", linewidth=1.8, color="gray", alpha=0.5, zorder=2)

# Isochrones
iso_colors = [to_hex(c) for c in plt.cm.plasma(np.linspace(0.1, 0.85, len(snapshot_days)))]
iso_handles = []
for day, col in zip(snapshot_days, iso_colors):
    u_snap = U_tr.sol(day * SECONDS_PER_DAY)
    plot_phreatic_surface(
        ax_iso,
        coords,
        u_snap,
        triangles=triangles,
        color=col,
        linestyle="-",
        linewidths=1.8,
        label=None,
    )
    iso_handles.append(Line2D([0], [0], color=col, linewidth=1.8, linestyle="-", label=f"$t = {day:g}$ d"))

plot_phreatic_surface(
    ax_iso,
    coords,
    h_steady,
    triangles=triangles,
    color="k",
    linestyle="--",
    linewidths=2.2,
    label=None,
)
iso_handles.append(Line2D([0], [0], color="k", linewidth=2.2, linestyle="--", label="Steady state"))

ax_iso.set_xlabel("Distance (m)")
ax_iso.set_ylabel("Elevation (m)")
ax_iso.set_title("Unsaturated Phreatic Surface Isochrones ($h = y$) vs. Steady State")
ax_iso.legend(handles=iso_handles, loc="upper right", ncol=2, frameon=True)
ax_iso.grid(True, linestyle="--", alpha=0.4)
ax_iso.axis("equal")
fig_iso.savefig("examples/paper/figures/non_sat_tr_phreatic_isochrones.png", dpi=300, bbox_inches="tight")

# 7C. Convergence
# ---------------
t_days = U_tr.t / SECONDS_PER_DAY
linf_err = np.max(np.abs(U_tr.y - h_steady[:, None]), axis=0)
rmse_err = np.sqrt(np.mean((U_tr.y - h_steady[:, None]) ** 2, axis=0))

probe_targets = {
    "Upstream rockfill (12, 3)": np.array([12.0, 3.0]),
    "Upstream core face (21.5, 5)": np.array([21.5, 5.0]),
    "Clay core center (25, 3)": np.array([25.0, 3.0]),
    "Core cutoff base (25, -2)": np.array([25.0, -2.0]),
    "Downstream core face (28.5, 5)": np.array([28.5, 5.0]),
    "Downstream foundation (35, -2)": np.array([35.0, -2.0]),
}

fig_conv, (ax_mesh, ax_p, ax_err) = plt.subplots(1, 3, figsize=(11, 4.2), layout="constrained")

ax_mesh.triplot(coords[:, 0], coords[:, 1], triangles, color="0.75", linewidth=0.5, zorder=1)
ax_mesh.axis("equal")
ax_mesh.set_title("(a) Mesh with Piezometer Locations")

colors = ["#FF7F00", "#FFFF33", "#E41A1C", "#377EB8", "#4DAF4A", "#984EA3"]
for (label, pt), color in zip(probe_targets.items(), colors):
    ax_mesh.scatter(pt[0], pt[1], s=18, color=color)
    idx = int(np.argmin(np.linalg.norm(coords - pt, axis=1)))
    ax_p.plot(t_days, U_tr.y[idx, :], linewidth=1.7, color=color, label=label)

ax_p.set_xlabel("Time (days)")
ax_p.set_ylabel("Total head $h$ (m)")
ax_p.set_title("(b) Piezometer Head Evolution")
ax_p.grid(True, linestyle="--", alpha=0.4)
ax_p.legend(loc="best", fontsize=7.5, frameon=True)

ax_err.semilogy(t_days, linf_err, color="#E41A1C", linewidth=1.9, label=r"$\|u(t) - u_{\mathrm{steady}}\|_\infty$")
ax_err.semilogy(t_days, rmse_err, color="#377EB8", linestyle="--", linewidth=1.9, label=r"$\mathrm{RMSE}(u(t) - u_{\mathrm{steady}})$")
ax_err.set_xlabel("Time (days)")
ax_err.set_ylabel("Error vs. steady state (m)")
ax_err.set_title("(c) Asymptotic Convergence to Steady State")
ax_err.grid(True, which="both", linestyle="--", alpha=0.4)
ax_err.legend(loc="upper right", frameon=True)

fig_conv.suptitle("Transient Unsaturated Flow: Piezometer Histories & Steady-State Convergence")
fig_conv.savefig("examples/paper/figures/non_sat_tr_convergence.png", dpi=300, bbox_inches="tight")

# 7D. Snapshots GIF into `non_sat_tr.gif`
# ---------------------------------------
gif_days = np.concatenate(([0.0], np.geomspace(0.01, 100.0, 59)))
fig_gif, ax_gif = plt.subplots(figsize=(10, 3.6), layout="constrained")

# Initialize colorbar once from a dummy contourf at t = 0
tcf0 = ax_gif.tricontourf(coords[:, 0], coords[:, 1], triangles, U0, levels=levels, cmap="inferno")
cbar_gif = fig_gif.colorbar(tcf0, ax=ax_gif, shrink=0.9, pad=0.02)
cbar_gif.set_label("Total head $h$ (m)")


def update_frame(frame_idx: int) -> None:
    """Render a single time frame of the transient unsaturated head and phreatic surface."""
    day = gif_days[frame_idx]
    u_frame = U0 if day == 0.0 else U_tr.sol(day * SECONDS_PER_DAY)
    ax_gif.clear()
    ax_gif.tricontourf(coords[:, 0], coords[:, 1], triangles, np.clip(u_frame, 0.0, 8.0), levels=levels, cmap="inferno")
    ax_gif.tricontour(coords[:, 0], coords[:, 1], triangles, u_frame, levels=levels, colors="k", linewidths=0.4, alpha=0.55)
    for xs, ys in interface_segments:
        ax_gif.plot(xs, ys, linestyle="--", linewidth=1.6, color="gray", alpha=0.5)
    plot_phreatic_surface(
        ax_gif,
        coords,
        u_frame,
        triangles=triangles,
        color="#E41A1C",
        linestyle="--",
        linewidths=1.6,
        label=None,
    )
    ax_gif.set_xlabel("Distance (m)")
    ax_gif.set_ylabel("Elevation (m)")
    ax_gif.set_title(f"Transient Unsaturated Flow in Five-Layer Dam ($t = {day:.2f}$ days)")
    ax_gif.grid(True, linestyle="--", alpha=0.4)
    ax_gif.set_aspect("equal")


ani = FuncAnimation(fig_gif, update_frame, frames=len(gif_days), interval=100)
ani.save("examples/paper/figures/non_sat_tr.gif", writer=PillowWriter(fps=10), dpi=150)
print("Saved animation: examples/paper/figures/non_sat_tr.gif")

plt.show()

