"""Checks on the written cases that do not need OpenFOAM."""
import json
import os
import re
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np                                              # noqa: E402

from bedflow.foam_case import bed_case, sphere_case             # noqa: E402
from bedflow.gas import FlowState                               # noqa: E402
from bedflow.packing import random_packing                      # noqa: E402

NUM = r"[-+0-9.eE]+"


def read(case, rel):
    with open(os.path.join(case, rel), "rb") as f:
        return f.read()


class Cases(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.case = os.path.join(self.tmp.name, "c")

    def tearDown(self):
        self.tmp.cleanup()

    def check_files(self):
        for folder, _, files in os.walk(self.case):
            for name in files:
                if name.endswith((".npz", ".json")):
                    continue
                raw = read(folder, name)
                self.assertNotIn(b"\r", raw, name)
                if name != "Allrun":
                    for a, b in (b"{}", b"()"):
                        self.assertEqual(raw.count(a), raw.count(b), name)

    def spheres(self):
        text = read(self.case, "system/snappyHexMeshDict").decode()
        rows = re.findall(rf"p\d+ {{ type searchableSphere; centre \(({NUM}) ({NUM}) ({NUM})\); radius ({NUM});", text)
        inside = re.search(rf"locationInMesh \(({NUM}) ({NUM}) ({NUM})\)", text).groups()
        return np.array(rows, float), np.array(inside, float)

    def test_sphere(self):
        sphere_case(self.case, FlowState())
        self.check_files()
        self.assertEqual(len(self.spheres()[0]), 1)

    def test_bed(self):
        st, p = FlowState(u=2.0), random_packing(0.45, L=3.0, seed=1)
        bed_case(self.case, p, st, cells_per_d=10)
        self.check_files()
        s, inside = self.spheres()
        with open(os.path.join(self.case, "case.json")) as f:
            info = json.load(f)
        self.assertEqual(len(s), info["n_patches"])
        # the seed point of the mesh lies in the gas
        self.assertTrue(np.all(np.linalg.norm(s[:, :3] - inside, axis=1) > s[:, 3]))
        # the two planes are one period apart and cut the same pellets
        z = info["planes"]
        self.assertAlmostEqual(z[1] - z[0], p.L * st.d, places=12)
        cut = [np.sort(np.round(s[np.abs(s[:, 2] - q) < s[:, 3], 0], 8)) for q in z]
        np.testing.assert_allclose(*cut)

    def test_one_layer_is_refused(self):
        with self.assertRaises(ValueError):
            bed_case(self.case, random_packing(0.5, L=3.0), FlowState(), layers=1)


if __name__ == "__main__":
    unittest.main()
