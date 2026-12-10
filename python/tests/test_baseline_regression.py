"""Regression test: verify crank_nicolson_baseline.py reproduces the repository Excel data."""

import runpy
import unittest
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "python" / "solvers" / "crank_nicolson_baseline.py"
XLSX_PATH = REPO_ROOT / "results" / "data" / "Crank-Nicholson Error Calculation.xlsx"
FIG_PATH = REPO_ROOT / "results" / "figures" / "baseline_crank_nicolson.png"


def load_excel_cn_and_mol():
    """Parse CN (cols H..L) and MoL (cols A..E) blocks from the copied repo workbook."""
    with zipfile.ZipFile(XLSX_PATH, "r") as z:
        root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in root.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row"):
        rnum = int(row.attrib.get("r"))
        if 3 <= rnum <= 608:
            vals = {}
            for c in row.findall("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c"):
                col = "".join(ch for ch in c.attrib.get("r") if ch.isalpha())
                v_el = c.find("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v")
                if v_el is not None and v_el.text is not None:
                    try:
                        vals[col] = float(v_el.text)
                    except ValueError:
                        vals[col] = v_el.text
            rows.append(vals)

    assert len(rows) == 606, f"Expected 606 rows (6x101), got {len(rows)}"
    nr, nt_snaps = 101, 6
    mol = {k: np.zeros((nr, nt_snaps)) for k in ("t", "r", "Nn", "Nt", "Ch")}
    cn = {k: np.zeros((nr, nt_snaps)) for k in ("t", "r", "Nn", "Nt", "Ch")}
    for b in range(nt_snaps):
        block = rows[b * nr : (b + 1) * nr]
        mol["t"][:, b] = [row["A"] for row in block]
        mol["r"][:, b] = [row["B"] for row in block]
        mol["Nn"][:, b] = [row["C"] for row in block]
        mol["Nt"][:, b] = [row["D"] for row in block]
        mol["Ch"][:, b] = [row["E"] for row in block]
        cn["r"][:, b] = [row["H"] for row in block]
        cn["t"][:, b] = [row["I"] for row in block]
        cn["Nn"][:, b] = [row["J"] for row in block]
        cn["Nt"][:, b] = [row["K"] for row in block]
        cn["Ch"][:, b] = [row["L"] for row in block]
    return mol, cn


class TestBaselineRegression(unittest.TestCase):
    def test_reproduces_repo_crank_nicolson_outputs(self):
        ns = runpy.run_path(str(SCRIPT_PATH))
        mol, cn = load_excel_cn_and_mol()

        r = ns["r"]
        nn_hist = ns["N_n_history"]
        nt_hist = ns["N_t_history"]
        ch_hist = ns["C_h_history"]
        snapshot_times = ns["snapshot_times"]
        dt = ns["dt"]

        self.assertEqual(len(r), 101)
        self.assertEqual(snapshot_times, [0, 100, 200, 300, 400, 499])
        self.assertTrue(FIG_PATH.exists() and FIG_PATH.stat().st_size > 10000)

        for b in range(6):
            np.testing.assert_allclose(r, cn["r"][:, b], rtol=1e-12, atol=1e-12)
            t_days = snapshot_times[b] * dt / 86400.0
            self.assertAlmostEqual(t_days, cn["t"][0, b], places=10)
            np.testing.assert_allclose(nn_hist[:, b], cn["Nn"][:, b], rtol=1e-12, atol=1e-7)
            np.testing.assert_allclose(nt_hist[:, b], cn["Nt"][:, b], rtol=1e-12, atol=1e-7)
            np.testing.assert_allclose(ch_hist[:, b], cn["Ch"][:, b], rtol=1e-12, atol=1e-20)

        # Verify true relative error vs MoL baseline matches Excel row 609 summary (%)
        nn_rel = np.abs(mol["Nn"] - nn_hist) / mol["Nn"]
        nt_rel = np.abs(mol["Nt"] - nt_hist) / mol["Nt"]
        ch_mask = mol["Ch"] > 0
        ch_rel_all_pos = np.abs(mol["Ch"][ch_mask] - ch_hist[ch_mask]) / mol["Ch"][ch_mask]
        # Excel cell Q609 uses AVERAGEIF(Q22:Q608, ">0")*100, starting at row 22 (flat index 19)
        mol_ch_flat = mol["Ch"].T.ravel()[19:]
        cn_ch_flat = ch_hist.T.ravel()[19:]
        q22_pos = mol_ch_flat > 0
        ch_rel_q22 = np.abs(mol_ch_flat[q22_pos] - cn_ch_flat[q22_pos]) / mol_ch_flat[q22_pos]

        print(
            f"Mean rel error vs MoL (%): Nn={nn_rel.mean()*100:.6f}%, "
            f"Nt={nt_rel.mean()*100:.6f}%, Ch(all>0)={ch_rel_all_pos.mean()*100:.6f}%, "
            f"Ch(Q22:Q608>0)={ch_rel_q22.mean()*100:.6f}%"
        )
        self.assertAlmostEqual(nn_rel.mean() * 100, 0.0896784, places=4)
        self.assertAlmostEqual(nt_rel.mean() * 100, 1.1381430, places=4)
        self.assertAlmostEqual(ch_rel_q22.mean() * 100, 2.6851365, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
