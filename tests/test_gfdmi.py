"""Unit and numerical regression tests for GFDM.GFDMI_2D_problem and utils."""

import numpy as np
import pytest
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay

from GFDFlow.GFDM import GFDMI_2D_problem
from GFDFlow.utils import compute_M_matrix, compute_M_matrix_neumann


@pytest.fixture(scope="module")
def unit_star_mesh():
    """Five-node star mesh on [0, 1]^2."""
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]])
    triangles = np.array([[0, 1, 4], [1, 3, 4], [3, 2, 4], [2, 0, 4]])
    return coords, triangles


@pytest.fixture(scope="module")
def rect_grid_mesh():
    """Structured 5x5 Delaunay mesh on [0, 1]^2."""
    x = np.linspace(0.0, 1.0, 5)
    y = np.linspace(0.0, 1.0, 5)
    X, Y = np.meshgrid(x, y)
    coords = np.vstack([X.ravel(), Y.ravel()]).T
    triangles = Delaunay(coords).simplices
    return coords, triangles


def test_gfdmi_initialization(unit_star_mesh):
    coords, triangles = unit_star_mesh
    normal_vectors = np.zeros_like(coords)
    L = np.array([0, 0, 0, 1, 0, 1])

    problem = GFDMI_2D_problem(coords, triangles, normal_vectors, L, lambda p: 0.0)
    assert problem.coords.shape == (5, 2)
    assert problem.triangles.shape == (4, 3)


def test_support_nodes(unit_star_mesh):
    coords, triangles = unit_star_mesh
    normal_vectors = np.zeros_like(coords)
    L = np.array([0, 0, 0, 1, 0, 1])

    problem = GFDMI_2D_problem(coords, triangles, normal_vectors, L, lambda p: 0.0)
    s_nodes = problem.support_stencils[4]
    assert len(s_nodes) >= 5
    assert 4 in s_nodes


def test_simple_laplacian_accuracy(rect_grid_mesh):
    """Verify exact recovery of linear harmonic field u(x, y) = 2x - 3y + 1."""
    coords, triangles = rect_grid_mesh
    normal_vectors = np.zeros_like(coords)
    L = np.array([0, 0, 0, 1, 0, 1])

    problem = GFDMI_2D_problem(coords, triangles, normal_vectors, L, lambda p: 0.0)
    problem.material("mat", lambda p: 1.0, np.arange(len(coords)))

    bnd = np.where(
        (coords[:, 0] == 0.0) | (coords[:, 0] == 1.0) | (coords[:, 1] == 0.0) | (coords[:, 1] == 1.0)
    )[0]
    exact_fn = lambda p: 2.0 * p[0] - 3.0 * p[1] + 1.0
    problem.dirichlet_boundary("all", bnd, exact_fn)

    K, F = problem.continuous_discretization()
    assert K.shape == (25, 25)
    assert len(F) == 25

    u = spsolve(K.tocsr(), F)
    expected = np.array([exact_fn(p) for p in coords])
    np.testing.assert_allclose(u, expected, atol=1e-10)


def test_mixed_dirichlet_neumann_laplacian(rect_grid_mesh):
    """Verify mixed Dirichlet/Neumann Laplace solve recovers u(x, y) = x."""
    coords, triangles = rect_grid_mesh
    normal_vectors = np.zeros_like(coords)
    left = np.where(coords[:, 0] == 0.0)[0]
    right = np.where(coords[:, 0] == 1.0)[0]
    bottom = np.where((coords[:, 1] == 0.0) & (coords[:, 0] > 0.0) & (coords[:, 0] < 1.0))[0]
    top = np.where((coords[:, 1] == 1.0) & (coords[:, 0] > 0.0) & (coords[:, 0] < 1.0))[0]
    normal_vectors[bottom] = [0.0, -1.0]
    normal_vectors[top] = [0.0, 1.0]

    interior = np.setdiff1d(np.arange(len(coords)), np.concatenate([left, right, bottom, top]))
    problem = GFDMI_2D_problem(coords, triangles, normal_vectors, np.array([0, 0, 0, 1, 0, 1]), lambda p: 0.0)
    problem.material("mat", lambda p: 1.0, interior)
    problem.dirichlet_boundary("left", left, lambda p: 0.0)
    problem.dirichlet_boundary("right", right, lambda p: 1.0)
    problem.neumann_boundary("bottom", lambda p: 1.0, bottom, lambda p: 0.0)
    problem.neumann_boundary("top", lambda p: 1.0, top, lambda p: 0.0)

    K, F = problem.continuous_discretization()
    u = spsolve(K.tocsr(), F)
    np.testing.assert_allclose(u, coords[:, 0], atol=1e-10)


def test_two_material_interface_flux_continuity():
    """Verify piecewise-linear exact solution across a two-material interface."""
    x = np.linspace(0.0, 2.0, 9)
    y = np.linspace(0.0, 1.0, 5)
    X, Y = np.meshgrid(x, y)
    coords = np.vstack([X.ravel(), Y.ravel()]).T
    triangles = Delaunay(coords).simplices

    normal_vectors = np.zeros_like(coords)
    bnd = np.where(
        (coords[:, 0] == 0.0) | (coords[:, 0] == 2.0) | (coords[:, 1] == 0.0) | (coords[:, 1] == 1.0)
    )[0]
    iface = np.where((coords[:, 0] == 1.0) & (coords[:, 1] > 0.0) & (coords[:, 1] < 1.0))[0]
    normal_vectors[iface] = [1.0, 0.0]

    mat1 = np.where((coords[:, 0] > 0.0) & (coords[:, 0] < 1.0) & (coords[:, 1] > 0.0) & (coords[:, 1] < 1.0))[0]
    mat2 = np.where((coords[:, 0] > 1.0) & (coords[:, 0] < 2.0) & (coords[:, 1] > 0.0) & (coords[:, 1] < 1.0))[0]
    mat1_all = np.where(coords[:, 0] < 1.0)[0]
    mat2_all = np.where(coords[:, 0] > 1.0)[0]

    k1_fn = lambda p: 1.0
    k2_fn = lambda p: 3.0
    exact_fn = lambda p: 3.0 * p[0] if p[0] <= 1.0 else p[0] + 2.0

    problem = GFDMI_2D_problem(coords, triangles, normal_vectors, np.array([0, 0, 0, 1, 0, 1]), lambda p: 0.0)
    problem.material("m1", k1_fn, mat1)
    problem.material("m2", k2_fn, mat2)
    problem.dirichlet_boundary("bnd", bnd, exact_fn)
    problem.interface("iface", k1_fn, k2_fn, iface, None, lambda p: 0.0, None, mat1_all, mat2_all)

    K, F = problem.continuous_discretization()
    u = spsolve(K.tocsr(), F)
    expected = np.array([exact_fn(p) for p in coords])
    np.testing.assert_allclose(u, expected, atol=1e-10)


def test_precomputed_stencils_and_m_pinv_equivalence(rect_grid_mesh):
    """Verify passing precomputed stencils and M_pinv yields identical K and F."""
    coords, triangles = rect_grid_mesh
    normal_vectors = np.zeros_like(coords)
    L = np.array([0, 0, 0, 1, 0, 1])
    bnd = np.where(
        (coords[:, 0] == 0.0) | (coords[:, 0] == 1.0) | (coords[:, 1] == 0.0) | (coords[:, 1] == 1.0)
    )[0]

    p1 = GFDMI_2D_problem(coords, triangles, normal_vectors, L, lambda p: 0.0)
    p1.material("mat", lambda p: 1.0, np.arange(len(coords)))
    p1.dirichlet_boundary("all", bnd, lambda p: p[0] + p[1])
    K1, F1 = p1.continuous_discretization()

    p2 = GFDMI_2D_problem(
        coords,
        triangles,
        normal_vectors,
        L,
        lambda p: 0.0,
        support_stencils=p1.support_stencils,
        M_pinv=p1.M_pinv,
    )
    p2.material("mat", lambda p: 1.0, np.arange(len(coords)))
    p2.dirichlet_boundary("all", bnd, lambda p: p[0] + p[1])
    K2, F2 = p2.continuous_discretization()

    np.testing.assert_allclose(K1.toarray(), K2.toarray(), atol=1e-14)
    np.testing.assert_allclose(F1, F2, atol=1e-14)


def test_neumann_stencils_and_m_pinv(unit_star_mesh):
    """Verify that Neumann boundary nodes compute M_pinv via compute_M_matrix_neumann."""
    coords, triangles = unit_star_mesh
    normal_vectors = np.zeros((5, 2))
    normal_vectors[1] = [1.0, 0.0]
    L = np.array([0, 0, 0, 1, 0, 1])

    problem = GFDMI_2D_problem(coords, triangles, normal_vectors, L, lambda p: 0.0)

    stencil_1 = problem.support_stencils[1]
    expected_M_neu = compute_M_matrix_neumann(1, stencil_1, coords, normal_vectors[1])
    expected_pinv_neu = np.linalg.pinv(expected_M_neu)
    assert problem.M_pinv[1].shape == (len(stencil_1) + 1, 6)
    np.testing.assert_allclose(problem.M_pinv[1], expected_pinv_neu)

    stencil_0 = problem.support_stencils[0]
    expected_M_std = compute_M_matrix(0, stencil_0, coords)
    expected_pinv_std = np.linalg.pinv(expected_M_std)
    assert problem.M_pinv[0].shape == (len(stencil_0), 6)
    np.testing.assert_allclose(problem.M_pinv[0], expected_pinv_std)
