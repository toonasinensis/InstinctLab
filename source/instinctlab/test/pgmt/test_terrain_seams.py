"""Regression for vertical rays through float32 height-field tile seams."""

import torch
import unittest
from types import SimpleNamespace

from isaaclab.utils import instantiate
from isaaclab.utils.warp import convert_to_warp_mesh

from instinctlab.tasks.shadowing.pgmt.mdp.terrain_context import TerrainContext
from instinctlab.tasks.shadowing.pgmt.terrain_cfg import make_pgmt_terrain_cfg


class TerrainSeamTest(unittest.TestCase):
    def test_height_field_edges(self):
        cfg = make_pgmt_terrain_cfg()
        cfg.size = (20.4, 20.4)
        cfg.num_rows = cfg.num_cols = 2
        cfg.sub_terrains = {"slope_up": cfg.sub_terrains["slope_up"]}
        cfg.sub_terrains["slope_up"].proportion = 1.0
        mesh = instantiate(cfg, device="cpu").terrain_mesh
        terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_type="generator"))
        context = TerrainContext.__new__(TerrainContext)
        context.env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain))
        context._mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, "cpu")
        # The old mesh ended at -3.81e-7 m on the negative side of both axes.
        xy = torch.cartesian_prod(torch.tensor([-3e-7, -2e-7, -1e-7, 0.0, 1e-7]), torch.tensor([-5.0, 7.0]))
        heights, _, valid = context.query(torch.cat((xy, xy.flip(1))))
        self.assertTrue(valid.all())
        self.assertTrue((heights.abs() < 1e-4).all())
