"""Unit tests for the visualization module."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.spatial import Delaunay

from GFDFlow.visualization import (
    plot_geometry,
    plot_mesh,
    plot_nodes,
    plot_normal_vectors,
    plot_phreatic_surface,
    plot_solution_2d,
    plot_solution_3d,
    plot_solution_comparison_3d,
)


@pytest.fixture(scope="module")
def viz_data():
    """Shared grid, triangulation, sample fields, and normals for visualization tests."""
    x = np.linspace(0.0, 1.0, 6)
    y = np.linspace(0.0, 1.0, 6)
    X, Y = np.meshgrid(x, y)
    coords = np.vstack([X.ravel(), Y.ravel()]).T
    u = np.sin(np.pi * coords[:, 0]) * np.cos(np.pi * coords[:, 1])
    u_exact = u * 1.05
    triangles = Delaunay(coords).simplices

    normal_vecs = np.zeros((len(coords), 2))
    boundary = np.where((coords[:, 0] == 0.0) | (coords[:, 0] == 1.0))[0]
    normal_vecs[boundary, 0] = 1.0
    return coords, u, u_exact, triangles, normal_vecs, boundary


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_plot_solution_2d(viz_data):
    coords, u, _, _, _, boundary = viz_data
    fig, ax = plot_solution_2d(
        coords,
        u,
        levels=10,
        cmap="viridis",
        colorbar=True,
        colorbar_label="u",
        contour_lines=True,
        clabel=True,
        overlay_nodes={"Boundary": boundary},
        title="Test 2D",
    )
    assert fig is not None and ax is not None


def test_plot_solution_2d_with_triangles(viz_data):
    coords, u, _, triangles, _, boundary = viz_data
    fig, ax = plot_solution_2d(
        coords,
        u,
        triangles=triangles,
        levels=10,
        overlay_nodes=[("Bnd", boundary)],
    )
    assert fig is not None and ax is not None


def test_plot_solution_3d(viz_data):
    coords, u, _, triangles, _, _ = viz_data
    fig, ax = plot_solution_3d(
        coords,
        u,
        triangles=triangles,
        cmap="plasma",
        colorbar=True,
        view_init=(30, -60),
        title="Test 3D",
    )
    assert fig is not None and ax is not None


def test_plot_solution_comparison_3d(viz_data):
    coords, u, u_exact, triangles, _, _ = viz_data
    fig, ax = plot_solution_comparison_3d(
        coords,
        u,
        u_exact,
        triangles=triangles,
        num_label="Numerical",
        exact_label="Exact",
        view_init=(20, -50),
        title="Comparison 3D",
    )
    assert fig is not None and ax is not None


def test_plot_nodes(viz_data):
    coords, _, _, _, _, boundary = viz_data
    fig, ax = plot_nodes(
        coords,
        {"Interior": np.arange(10), "Boundary": boundary},
        point_size=15,
        colors=["blue", "red"],
        title="Test Nodes",
    )
    assert fig is not None and ax is not None


def test_plot_normal_vectors(viz_data):
    coords, _, _, _, normal_vecs, boundary = viz_data
    fig, ax = plot_normal_vectors(
        coords,
        normal_vecs,
        boundary_nodes=(boundary,),
        quiver_color="red",
        title="Test Normals",
    )
    assert fig is not None and ax is not None


def test_plot_phreatic_surface(viz_data):
    coords, u, _, triangles, _, _ = viz_data
    _, ax = plt.subplots()
    plot_phreatic_surface(ax, coords, u, triangles=triangles)
    assert ax is not None


def test_plot_mesh(viz_data):
    coords, _, _, triangles, _, _ = viz_data
    fig, ax = plot_mesh(
        coords=coords,
        triangles=triangles,
        title="Test Mesh",
        suptitle="Subtitle",
    )
    assert fig is not None and ax is not None


def test_plot_geometry():
    cfg = pytest.importorskip("calfem.geometry")
    g = cfg.Geometry()
    g.point([0, 0])
    g.point([1, 0])
    g.point([0, 1])
    g.line([0, 1])
    g.line([1, 2])
    g.line([2, 0])
    fig, ax = plot_geometry(g, title="Test Geometry")
    assert fig is not None and ax is not None
