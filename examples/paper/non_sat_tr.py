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

# Internal interfaces with continuous normal flux balance
# Note: On interface_e, outward normal_vecs point from clay into foundation;
# on interface_f, they point from rock into clay.
problem.interface("interface_a", k_rock_fn, k_found_fn, ia_nodes, None, iface_src_fn, None, rock_nodes, foundation_nodes)
problem.interface("interface_b", k_rock_fn, k_found_fn, ib_nodes, None, iface_src_fn, None, rock_nodes, foundation_nodes)
problem.interface("interface_c", k_clay_fn, k_rock_fn, ic_nodes, None, iface_src_fn, None, clay_nodes, rock_nodes)
problem.interface("interface_d", k_clay_fn, k_found_fn, id_nodes, None, iface_src_fn, None, clay_nodes, foundation_nodes)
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

