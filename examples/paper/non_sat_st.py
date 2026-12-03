"""Stationary Unsaturated Groundwater Flow (Richards Equation) in a Five-Layer Dam.

This module solves the 2D steady-state unsaturated seepage problem for the
five-layered embankment dam with central clay core and foundation described in
Section 4.2.3 (Table 2) of Chávez-Negrete et al. (2023/2024), using the
Generalized Finite Difference Method (GFDM).

Governing Equation
------------------
Within each isotropic material subdomain :math:`\\Omega_i` (Eqs. 14–15):

.. math::
    \\nabla \\cdot \\left( K(\\psi) \\nabla h \\right) = 0,
    \\qquad \\psi = h - y,
    \\qquad K(\\psi) = k_i \\, k_r(s)

where :math:`h(x, y)` is the total hydraulic head (m), :math:`\\psi` is the
pressure head (m), :math:`s = \\max(-\\gamma_w \\psi,\\, 0)` is the matric
suction (kPa), :math:`k_i` is the isotropic saturated hydraulic conductivity
(m/s), and :math:`k_r(s) \\in (0, 1]` is the van Genuchten–Mualem relative
conductivity (Eqs. 16–17):

.. math::
    \\theta_w(s) = \\left[ 1 + (\\alpha s)^n \\right]^{-m}, \\qquad
    k_r(\\theta_w) = \\sqrt{\\theta_w} \\left[ 1 - \\left(1 - \\theta_w^{1/m}\\right)^m \\right]^2

with :math:`m = 1 - 1/n`. In expanded strong form:

.. math::
    K(\\psi) \\left( \\nabla^2 h + \\nabla(\\ln k_r) \\cdot \\nabla h \\right) = 0

Material Properties
-------------------
- **Rockfill shells** (upstream and downstream): :math:`k_{\\text{rock}} = 10^{-4}\\text{ m/s}`
- **Clay core & cutoff wall**: :math:`k_{\\text{clay}} = 10^{-6}\\text{ m/s}`
- **Soil foundation**: :math:`k_{\\text{foundation}} = 10^{-4}\\text{ m/s}`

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
from scipy.sparse.linalg import spsolve

from GFDFlow.GFDM import GFDMI_2D_problem
from GFDFlow.visualization import plot_phreatic_surface

plt.style.use(["seaborn-v0_8-paper"])
plt.rcParams["figure.autolayout"] = True

# ==============================================================================
# 2. Load Precomputed Mesh Data and GFDM Stencils
# ==============================================================================
mesh_path = "examples/paper/mesh_data.json"
with open(mesh_path, "r") as f:
  mesh_data = json.load(f)

coords = np.array(mesh_data["coords"])
triangles = np.array(mesh_data["triangles"])
normal_vecs = np.array(mesh_data["normal_vecs"])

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
# Saturated hydraulic conductivities from Table 2 of Chavez et al. (2023/2024)
k_rock = 1e-4        # Rockfill shells: 0.0001 m/s
k_clay = 1e-6        # Clay core & cutoff: 1e-06 m/s
k_foundation = 1e-4  # Soil foundation: 0.0001 m/s

# Boundary and source values
h_left = 8.0               # Upstream reservoir total head (m)
h_right = 0.0              # Downstream drain total head (m)
h_neumann_zero = 0.0       # Impermeable / zero-flux boundary
h_source = 0.0             # Volumetric source term
h_interface_source = 0.0   # Interface flux jump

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

# Materials
problem.material("rock", lambda p: k_rock, rock_nodes)
problem.material("clay", lambda p: k_clay, clay_nodes)
problem.material("foundation", lambda p: k_foundation, foundation_nodes)

# Boundaries
problem.dirichlet_boundary("left", left_nodes, lambda p: h_left)
problem.dirichlet_boundary("right", right_nodes, lambda p: h_right)
problem.neumann_boundary("bottom", lambda p: k_foundation, bottom_nodes, lambda p: h_neumann_zero)
problem.neumann_boundary("top", lambda p: k_rock, top_nodes, lambda p: h_neumann_zero)

# Internal interfaces with continuous normal flux balance
k_rock_fn = lambda p: k_rock
k_clay_fn = lambda p: k_clay
k_found_fn = lambda p: k_foundation
iface_src_fn = lambda p: h_interface_source

problem.interface("interface_a", k_rock_fn, k_found_fn, ia_nodes, None, iface_src_fn, None, rock_nodes, foundation_nodes)
problem.interface("interface_b", k_rock_fn, k_found_fn, ib_nodes, None, iface_src_fn, None, rock_nodes, foundation_nodes)
problem.interface("interface_c", k_clay_fn, k_rock_fn, ic_nodes, None, iface_src_fn, None, clay_nodes, rock_nodes)
problem.interface("interface_d", k_clay_fn, k_found_fn, id_nodes, None, iface_src_fn, None, clay_nodes, foundation_nodes)
problem.interface("interface_e", k_found_fn, k_clay_fn, ie_nodes, None, iface_src_fn, None, foundation_nodes, clay_nodes)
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

# Assemble saturated potential system D2 * h = F2 for the initial guess
D2, F2 = problem.continuous_discretization()


# ==============================================================================
# 4. Van Genuchten-Mualem Unsaturated Soil Model (Table 2 & Eqs. 16-17)
# ==============================================================================
gamma_w = 9.81                  # Unit weight of water (kN/m^3 == kPa/m)
theta_s = 0.50                  # Saturated water content (Table 2: theta_sat = 0.5)
theta_r = 0.0                   # Residual water content (implicit in Eq. 17)
alpha_kpa = 1.0 / 50.0          # Inverse air-entry suction (Table 2: 1/50 kPa^-1)
alpha_m = alpha_kpa * gamma_w   # Inverse air-entry suction converted to m^-1
n_vg = 1.4                      # Pore-size distribution exponent (Table 2: n = 1.4)
m_vg = 1.0 - 1.0 / n_vg         # Standard van Genuchten-Mualem m = 1 - 1/n
ell_mualem = 0.5                # Mualem exponent (Eq. 16: sqrt(theta_w))
kr_min = 1e-8                   # Numerical floor preventing singular dry stencils


def _van_genuchten_kr(
    psi: float | np.ndarray,
    alpha: float = alpha_m,
    n: float = n_vg,
    m: float = m_vg,
    ell: float = ell_mualem,
    kr_floor: float = kr_min,
) -> np.ndarray:
    """Evaluate van Genuchten-Mualem relative hydraulic conductivity :math:`k_r(\\psi)`.

    Parameters
    ----------
    psi : float or numpy.ndarray
        Pressure head :math:`\\psi = h - y` in meters (:math:`\\psi < 0` in vadose zone).
    alpha : float, default=alpha_m
        Inverse air-entry suction parameter in :math:`\\text{m}^{-1}`.
    n : float, default=n_vg
        Pore-size distribution exponent (:math:`n > 1`).
    m : float, default=m_vg
        Mualem exponent :math:`m = 1 - 1/n`.
    ell : float, default=ell_mualem
        Mualem pore-connectivity exponent.
    kr_floor : float, default=kr_min
        Lower numerical bound preventing singular dry stencils.

    Returns
    -------
    numpy.ndarray
        Dimensionless relative permeability :math:`k_r \\in [k_{r,\\min}, 1]`.
    """
    psi_arr = np.asarray(psi, dtype=np.float64)
    kr = np.ones_like(psi_arr)
    unsat = psi_arr < 0.0
    if np.any(unsat):
        se = (1.0 + (alpha * (-psi_arr[unsat])) ** n) ** (-m)
        bracket = 1.0 - (1.0 - se ** (1.0 / m)) ** m
        kr[unsat] = np.maximum((se ** ell) * (bracket ** 2), kr_floor)
    return kr


# ==============================================================================
# 5. Precompute Geometric Operators & Constant Sparse Topology
# ==============================================================================
tol_head = 1e-6                 # Relative L_inf head increment tolerance
tol_residual = 1e-9             # Unlagged nonlinear residual tolerance
max_iter = 100                  # Maximum Picard iterations
initial_omega = 0.8             # Initial under-relaxation factor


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
    ("id", k_clay, k_foundation, id_nodes, clay_nodes, foundation_nodes),
    ("ie", k_foundation, k_clay, ie_nodes, foundation_nodes, clay_nodes),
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


# Precompute constant interior star operators and sparse matrix topology
n_nodes = coords.shape[0]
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

dir_nodes = np.concatenate((left_nodes, right_nodes))
row_chunks.append(dir_nodes)
col_chunks.append(dir_nodes)

all_rows = np.concatenate(row_chunks)
all_cols = np.concatenate(col_chunks)
dir_zero_mask = np.isin(all_rows, dir_nodes)
dir_zero_mask[-dir_nodes.shape[0]:] = False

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

    val_chunks.append(np.ones(dir_nodes.shape[0], dtype=np.float64))
    vals = np.concatenate(val_chunks)
    vals[dir_zero_mask] = 0.0

    k_mat = sp.coo_matrix((vals, (all_rows, all_cols)), shape=(n_nodes, n_nodes)).tocsr()
    k_mat.eliminate_zeros()
    return k_mat, rhs_template


# ==============================================================================
# 6. Picard Solver
# ==============================================================================
# Initial guess from saturated potential solution
h_potential = np.asarray(spsolve(D2, F2), dtype=np.float64)
h = h_potential.copy()

h_scale = max(float(coords[:, 1].max() - coords[:, 1].min()), abs(h_left - h_right))
ladder = [initial_omega, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]
rung = 0
best_diff = float("inf")
stalled_sweeps = 0
record_low_streak = 0
step_up_threshold = 10

head_diff_history = []
residual_history = []
omega_history = []

for it in range(1, max_iter + 1):
    kr_m = _van_genuchten_kr(h - coords[:, 1])
    K_mat, rhs = assemble_richards_system(kr_m)
    nl_res = float(np.max(np.abs(K_mat @ h - rhs)))
    h_star = np.asarray(spsolve(K_mat, rhs), dtype=np.float64)
    raw_diff = float(np.max(np.abs(h_star - h)))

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
    h_next = h + omega * (h_star - h)
    step_diff = float(np.max(np.abs(h_next - h)))

    head_diff_history.append(step_diff)
    residual_history.append(nl_res)
    omega_history.append(omega)
    h = h_next
    print(f"Iteration {it:02d}: omega = {omega:.2f}, step_diff = {step_diff:.4e} m, nl_res = {nl_res:.4e}")

    if raw_diff <= tol_head * h_scale and nl_res <= tol_residual:
        print(f"Picard converged in {it} iterations.")
        break
else:
    print(f"Picard reached max_iter={max_iter}.")


# ==============================================================================
# 7. Post-Processing and Visualization
# ==============================================================================
# Plot converged unsaturated hydraulic head and phreatic surface (h = y)
fig, ax = plt.subplots(figsize=(10, 3.5), layout="constrained")
levels = np.linspace(0.0, 8.0, 21)
tcf = ax.tricontourf(coords[:, 0], coords[:, 1], triangles, h, levels=levels, cmap="viridis")
ax.tricontour(coords[:, 0], coords[:, 1], triangles, h, levels=levels, colors="k", linewidths=0.5, alpha=0.6)
plot_phreatic_surface(
    ax,
    coords,
    h,
    triangles=triangles,
    color="#E41A1C",
    linestyle="--",
    linewidths=1.8,
    label="Phreatic surface ($h = y$)",
)
fig.colorbar(tcf, ax=ax, shrink=0.9, pad=0.02, label="Total head $h$ (m)")
ax.set_xlabel("Distance (m)")
ax.set_ylabel("Elevation (m)")
ax.set_title("Steady-State Unsaturated Richards Flow in Five-Layer Dam")
ax.grid(True, linestyle="--", alpha=0.4)
ax.axis("equal")
fig.savefig("examples/paper/figures/non_sat_st.png", dpi=300, bbox_inches="tight")

# Saturated vs Unsaturated phreatic surface comparison on mesh
from matplotlib.lines import Line2D

fig_cmp, ax_cmp = plt.subplots(figsize=(10, 3.6), layout="constrained")
ax_cmp.triplot(coords[:, 0], coords[:, 1], triangles, color="0.78", linewidth=0.45, zorder=1)

interface_segments = [
    ([3.0, 20.0], [0.0, 0.0]),    # interface_a
    ([30.0, 40.0], [0.0, 0.0]),   # interface_b
    ([23.0, 20.0], [10.0, 0.0]),  # interface_c
    ([20.0, 24.0], [0.0, -4.0]),  # interface_d
    ([30.0, 26.0], [0.0, -4.0]),  # interface_e
    ([27.0, 30.0], [10.0, 0.0]),  # interface_f
]
for xs, ys in interface_segments:
    ax_cmp.plot(xs, ys, linestyle=":", linewidth=1.5, color="navy", alpha=0.45, zorder=2)

plot_phreatic_surface(
    ax_cmp,
    coords,
    h_potential,
    triangles=triangles,
    color="#377EB8",
    linestyle="--",
    linewidths=2.0,
    label=None,
)
plot_phreatic_surface(
    ax_cmp,
    coords,
    h,
    triangles=triangles,
    color="#E41A1C",
    linestyle="-",
    linewidths=2.2,
    label=None,
)

cmp_handles = [
    Line2D([0], [0], color="#377EB8", linewidth=2.0, linestyle="--", label="Saturated potential ($h_{\\mathrm{sat}} = y$)"),
    Line2D([0], [0], color="#E41A1C", linewidth=2.2, linestyle="-", label="Unsaturated Richards ($h_{\\mathrm{unsat}} = y$)"),
    Line2D([0], [0], color="navy", linewidth=1.5, linestyle=":", alpha=0.6, label="Material interfaces"),
]
ax_cmp.legend(handles=cmp_handles, loc="upper right", frameon=True)
ax_cmp.set_xlabel("Distance (m)")
ax_cmp.set_ylabel("Elevation (m)")
ax_cmp.set_title("Phreatic Surface Comparison: Saturated Potential vs. Unsaturated Richards")
ax_cmp.grid(True, linestyle="--", alpha=0.4)
ax_cmp.axis("equal")
fig_cmp.savefig("examples/paper/figures/non_sat_vs_sat_phreatic.png", dpi=300, bbox_inches="tight")
plt.show()
