"""Данные листа «Лопатки» второй ступени без запуска КОМПАС."""

import unittest

import numpy as np

from modules.h16_selection import build
from modules.kompas.h16 import CASE, H16Source


class H16SheetTests(unittest.TestCase):
    def test_selected_stage(self):
        model = build(CASE)
        src = H16Source(model)
        self.assertTrue(model["checks"].passed.all())
        self.assertEqual(src.counts, {"СА2": 30, "РК2": 41})
        self.assertEqual(src.rho, ["0,181", "0,354", "0,467"])
        self.assertEqual(len(src.sp.query("SPLINE")), 36)
        self.assertEqual(len(src.sp.query("CIRCLE")), 66)
        self.assertEqual(len(src.sp.query("ARC")), 48)
        np.testing.assert_allclose(
            np.asarray(src.flow_angles).reshape(3, 4),
            [
                [17.321, 37.76, 90, 29.819],
                [17.321, 52.835, 90, 26.635],
                [17.321, 77.623, 90, 24.295],
            ],
            atol=0.0006,
        )
        for col, j in enumerate((0, 2, 4)):
            for rotor, name in enumerate(("СА2", "РК2")):
                dims = src.dimensions[2 * col + rotor]
                row = model["table"].set_index(["row", "section"]).loc[name, j]
                np.testing.assert_allclose(
                    [
                        dims[k]
                        for k in ("chord_mm", "gamma_deg", "pitch_mm", "width_mm")
                    ],
                    [row.chord_mm, row.gamma_deg, row.pitch_mm, row.axial_mm],
                    rtol=0,
                    atol=1e-8,
                )
