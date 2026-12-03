"""Transient Saturated vs. Unsaturated Phreatic Surface Comparison in a Five-Layer Dam.

This script solves both the transient saturated groundwater flow problem
(:math:`k_r \\equiv 1`) and the transient unsaturated Richards equation on the
five-layered embankment dam with central clay core and foundation from
Section 4.2.3 (Table 2) of Chávez-Negrete et al. (2023/2024), using the same
Generalized Finite Difference Method (GFDM) spatial operator and identical
physical elastic specific storage :math:`S_s` (:math:`10^{-4}\\text{ m}^{-1}` in
rockfill/foundation and :math:`10^{-3}\\text{ m}^{-1}` in the clay core).

Isolating the unsaturated constitutive terms (:math:`k_r(\\psi)` and moisture
capacity :math:`C(\\psi)`) under matching :math:`S_s` highlights the physical
retardation of the advancing phreatic surface (:math:`h = y`) through the
partially saturated zone.

References
----------
- Chávez-Negrete, C., Domínguez-Mota, F. J., & Román-Gutiérrez, R. (2023/2024).
  "Interface formulation for generalized finite difference method for solving
  groundwater flow." *Computers and Geotechnics*, Vol. 166, 105990.
  DOI: 10.1016/j.compgeo.2023.105990.
"""

# ==============================================================================
# 1. Imports and Plot Configuration
# ==============================================================================
import json

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import spsolve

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
# 3. Problem Parameters & Constitutive Model
# ==============================================================================
SECONDS_PER_DAY = 86_400.0

# Saturated hydraulic conductivities from Table 2 of Chavez et al. (2023/2024)
k_rock = 1e-4        # Rockfill shells: 0.0001 m/s
k_clay = 1e-6        # Clay core & cutoff: 1e-06 m/s
k_foundation = 1e-4  # Soil foundation: 0.0001 m/s

# Physical elastic specific storage S_s (m^-1), shared by both transient models
s_s_rock = 1e-4
s_s_clay = 1e-3
s_s_foundation = 1e-4

# Boundary values
h_left = 8.0   # Upstream reservoir total head (m)
h_right = 0.0  # Downstream drain total head (m)

# Van Genuchten-Mualem unsaturated soil parameters (Table 2 & Eqs. 16-17)
gamma_w = 9.81
theta_s = 0.50
theta_r = 0.0
alpha_kpa = 1.0 / 50.0
alpha_m = alpha_kpa * gamma_w
n_vg = 1.4
m_vg = 1.0 - 1.0 / n_vg
ell_mualem = 0.5
kr_min = 1e-8
floor_ratio = 1e-4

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


# ==============================================================================
# 4. GFDM Spatial Operators & Sparse Residual Evaluator
# ==============================================================================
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

# Outer Neumann boundaries (dh/dn = 0)
for b_nodes, default_ks in ((bottom_nodes, k_foundation), (top_nodes, k_rock)):
    for i in b_nodes:
        is_clay_cap = 23.0 < coords[i, 0] < 27.0 and abs(coords[i, 1]) > 3.9
        ks_i = k_clay if is_clay_cap else default_ks
        ghost_ops.append(build_ghost_op(int(i), support_stencils[int(i)], normal_vecs[int(i)], ks_i, coords, False))

# Six two-material interfaces (flux-continuous), aligned with outward normal_vecs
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

# Triple junctions at (20, 0) and (30, 0)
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
        _interf_accum[op["center"]] += abs(float(op["gn_unit"][0] / op["g_lap"][0]))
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


# ==============================================================================
# 5. Transient Saturated & Unsaturated Solutions (Matching S_s)
# ==============================================================================
U0 = np.zeros(n_nodes, dtype=np.float64)
U0[left_nodes] = h_left
U0[right_nodes] = h_right
t_span = (0.0, 100.0 * SECONDS_PER_DAY)

# 5A. Transient Saturated Solution (kr = 1, physical S_s)
# -------------------------------------------------------
K_sat, F_sat = assemble_richards_system(np.ones(n_nodes, dtype=np.float64))
h_sat_steady = np.asarray(spsolve(K_sat, F_sat), dtype=np.float64)

inv_cap_sat = 1.0 / (sigma_row * s_s_nodal)
inv_cap_sat[dirichlet_nodes] = 0.0

K_sat_lil = K_sat.tolil()
K_sat_lil[dirichlet_nodes, :] = 0.0
K_sat_tr = K_sat_lil.tocsc().multiply(inv_cap_sat[:, None]).tocsc()

F_sat_tr = F_sat.copy()
F_sat_tr[dirichlet_nodes] = 0.0
F_sat_tr *= inv_cap_sat

U_sat_tr = solve_ivp(
    lambda t, u: K_sat_tr @ u - F_sat_tr,
    t_span,
    U0,
    method="BDF",
    jac=lambda t, u: K_sat_tr,
    dense_output=True,
    rtol=1e-6,
    atol=1e-8,
)
sat_linf = float(np.max(np.abs(U_sat_tr.y[:, -1] - h_sat_steady)))
print(f"Saturated solve_ivp success={U_sat_tr.success}, steps={U_sat_tr.t.size}, L_inf to steady={sat_linf:.3e} m")

# 5B. Stationary Picard Baseline & Transient Unsaturated Solution (Richards)
# --------------------------------------------------------------------------
tol_head = 1e-6
tol_residual = 1e-9
max_iter = 100
h_unsat_steady = h_sat_steady.copy()
h_scale = max(float(coords[:, 1].max() - coords[:, 1].min()), abs(h_left - h_right))
ladder = [0.8, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]
rung = 0
best_diff = float("inf")
stalled_sweeps = 0
record_low_streak = 0
step_up_threshold = 10

for it in range(1, max_iter + 1):
    kr_m = _van_genuchten_kr(h_unsat_steady - coords[:, 1])
    K_mat, rhs = assemble_richards_system(kr_m)
    nl_res = float(np.max(np.abs(K_mat @ h_unsat_steady - rhs)))
    h_star = np.asarray(spsolve(K_mat, rhs), dtype=np.float64)
    raw_diff = float(np.max(np.abs(h_star - h_unsat_steady)))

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

    h_unsat_steady = h_unsat_steady + ladder[rung] * (h_star - h_unsat_steady)
    if raw_diff <= tol_head * h_scale and nl_res <= tol_residual:
        print(f"Unsaturated Picard converged in {it} iterations (res={nl_res:.3e}).")
        break

_K_pat_lil = K_sat.tolil()
_K_pat_lil[dirichlet_nodes, :] = 0.0
jac_sparsity = (_K_pat_lil.tocsr() != 0).astype(int)


def ode_rhs_unsat(t: float, h: np.ndarray) -> np.ndarray:
    """Evaluate semi-discrete transient Richards RHS dh/dt = (K(h) h - F) / (sigma * S(psi))."""
    psi = h - coords[:, 1]
    kr = _van_genuchten_kr(psi)
    cap = sigma_row * storage_capacity(psi)
    return eval_richards_residual(h, kr) / cap


U_unsat_tr = solve_ivp(
    ode_rhs_unsat,
    t_span,
    U0,
    method="BDF",
    jac_sparsity=jac_sparsity,
    dense_output=True,
    rtol=1e-4,
    atol=1e-6,
)
unsat_linf = float(np.max(np.abs(U_unsat_tr.y[:, -1] - h_unsat_steady)))
print(f"Unsaturated solve_ivp success={U_unsat_tr.success}, steps={U_unsat_tr.t.size}, L_inf to steady={unsat_linf:.3e} m")

# ==============================================================================
# 6. Phreatic Surface Comparison Across Time Snapshots
# ==============================================================================
snapshot_days = [0.001, 0.01, 0.1, 1.0, 5.0, 100.0]
interface_segments = [
    ([3.0, 20.0], [0.0, 0.0]),    # interface_a
    ([30.0, 40.0], [0.0, 0.0]),   # interface_b
    ([23.0, 20.0], [10.0, 0.0]),  # interface_c
    ([20.0, 24.0], [0.0, -4.0]),  # interface_d
    ([30.0, 26.0], [0.0, -4.0]),  # interface_e
    ([27.0, 30.0], [10.0, 0.0]),  # interface_f
]

fig_cmp, axes_cmp = plt.subplots(3, 2, figsize=(11, 5.6), sharex=True, sharey=True, layout="constrained")
for ax, day in zip(axes_cmp.ravel(), snapshot_days):
    t_sec = day * SECONDS_PER_DAY
    u_sat = U_sat_tr.sol(t_sec)
    u_unsat = U_unsat_tr.sol(t_sec)

    ax.triplot(coords[:, 0], coords[:, 1], triangles, color="0.82", linewidth=0.4, zorder=1)
    for xs, ys in interface_segments:
        ax.plot(xs, ys, linestyle=":", linewidth=1.3, color="navy", alpha=0.45, zorder=2)

    plot_phreatic_surface(
        ax,
        coords,
        u_sat,
        triangles=triangles,
        color="#377EB8",
        linestyle="--",
        linewidths=2.0,
        label=None,
    )
    plot_phreatic_surface(
        ax,
        coords,
        u_unsat,
        triangles=triangles,
        color="#E41A1C",
        linestyle="-",
        linewidths=2.2,
        label=None,
    )

    ax.set_title(f"$t = {day:g}$ day{'s' if day != 1.0 else ''}")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_aspect("equal")

for ax in axes_cmp[-1, :]:
    ax.set_xlabel("Distance (m)")
for ax in axes_cmp[:, 0]:
    ax.set_ylabel("Elevation (m)")

cmp_handles = [
    Line2D([0], [0], color="#377EB8", linewidth=2.0, linestyle="--", label=r"Saturated ($h_{\mathrm{sat}} = y$, same $S_s$)"),
    Line2D([0], [0], color="#E41A1C", linewidth=2.2, linestyle="-", label=r"Unsaturated Richards ($h_{\mathrm{unsat}} = y$)"),
    Line2D([0], [0], color="navy", linewidth=1.3, linestyle=":", alpha=0.6, label="Material interfaces"),
]
axes_cmp[0, 1].legend(handles=cmp_handles, loc="upper right", fontsize=8, frameon=True)
fig_cmp.suptitle(r"Phreatic Surface Evolution: Saturated vs. Unsaturated Richards (Same $S_s$)")
fig_cmp.savefig("examples/paper/figures/compare_sat_vs_non_sat_tr_phreatic.png", dpi=300, bbox_inches="tight")
print("Saved figure: examples/paper/figures/compare_sat_vs_non_sat_tr_phreatic.png")

plt.show()
