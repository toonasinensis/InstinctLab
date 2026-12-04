"""Loader for mesh files spawned through Isaac Lab's in-memory mesh path."""

from __future__ import annotations

import math
import os
import trimesh


def load_mesh_file(path: str) -> trimesh.Trimesh:
    """Load *path* as a single triangle mesh, expanding a leading ``~``.

    The mesh is loaded unprocessed so the vertices stay exactly as authored. A multi-object file becomes one
    concatenated mesh, and a file that holds no triangles is rejected because the USD mesh prim requires them.
    """
    mesh = trimesh.load_mesh(os.path.expanduser(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected a triangle mesh at '{path}', got {type(mesh).__name__}.")
    if len(mesh.faces) == 0:
        raise TypeError(f"Expected a triangle mesh at '{path}', got a mesh without faces.")
    return mesh


def limit_triangle_edge_length(mesh: trimesh.Trimesh, max_edge: float) -> trimesh.Trimesh:
    """Subdivide long triangle edges without changing the authored surface.

    Large terrain triangles can make mesh-convex contact witnesses nonlocal.
    This is a one-time mesh cooking operation, not a change to collision
    margins, terrain heights, winding, or the simulator integration step.
    Small triangles are retained. Texture coordinates are not interpolated;
    this helper is intended for terrain collision meshes.
    """
    if not math.isfinite(max_edge) or max_edge <= 0:
        raise ValueError(f"max_edge must be positive and finite, got {max_edge}.")
    longest = mesh.edges_unique_length.max(initial=0.0)
    if longest <= max_edge:
        return mesh
    iterations = math.ceil(math.log2(longest / max_edge)) + 1
    vertices, faces = trimesh.remesh.subdivide_to_size(
        mesh.vertices, mesh.faces, max_edge=max_edge, max_iter=iterations
    )
    result = trimesh.Trimesh(vertices=vertices, faces=faces, process=False, metadata=mesh.metadata)
    if result.edges_unique_length.max(initial=0.0) > max_edge * (1.0 + 1e-12):
        raise RuntimeError("Terrain subdivision did not reach the requested maximum edge length.")
    return result
