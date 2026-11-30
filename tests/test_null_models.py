"""Run with python -m unittest discover -s tests."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import igraph as ig
import jgf.igraph

MAIN = Path(__file__).resolve().parents[1] / "main.py"


class NullModelTest(unittest.TestCase):
    def invoke(self, graphs, **options):
        with TemporaryDirectory() as work:
            work = Path(work)
            jgf.igraph.save(graphs, str(work / "input.json.gz"), compressed=True)
            config = {"network": "input.json.gz", **options}
            (work / "config.json").write_text(json.dumps(config))
            result = subprocess.run(
                [sys.executable, str(MAIN), "config.json"],
                cwd=work, capture_output=True, text=True,
            )
            product = json.loads((work / "product.json").read_text())
            output = work / "output/network.json.gz"
            rows = jgf.igraph.load(str(output), compressed=True) if output.exists() else []
            return result, product, rows

    def test_every_graph_has_its_own_ensemble_and_weights(self):
        a, b = ig.Graph.Ring(6), ig.Graph.Ring(10, directed=True)
        a.es["weight"], b.es["weight"] = [1, 3] * 3, [5] * 10
        result, _, rows = self.invoke([a, b], count=3, weights="average")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(rows), 6)
        for i, expected in enumerate([a, b]):
            for j, row in enumerate(rows[3*i:3*i+3]):
                self.assertEqual(row["null-models-source-index"], i)
                self.assertEqual(row["null-models-sample-index"], j)
                self.assertEqual(row.vcount(), expected.vcount())
                self.assertEqual(row.ecount(), expected.ecount())
                self.assertEqual(row.is_directed(), expected.is_directed())
                self.assertEqual(row.es["weight"], [[2.0] * 6, [5.0] * 10][i])

    def test_barabasi_weights_follow_generated_edges(self):
        graph = ig.Graph.Ring(7)  # Nearest constant-m BA graph has 6 edges, not 7.
        graph.es["weight"] = list(range(1, 8))
        result, _, rows = self.invoke([graph], method="barabasi", weights="sample", count=2)
        self.assertEqual(result.returncode, 0, result.stderr)
        for row in rows:
            self.assertEqual(row.ecount(), 6)
            self.assertEqual(len(row.es["weight"]), row.ecount())
            self.assertTrue(set(row.es["weight"]).issubset(graph.es["weight"]))

    def test_configuration_retains_each_directed_degree_sequence(self):
        graph = ig.Graph(n=4, edges=[(0, 1), (0, 2), (1, 2), (3, 1)], directed=True)
        result, _, rows = self.invoke([graph], method="configuration", count=2,
                                      **{"configuration-method": "no_multiple"})
        self.assertEqual(result.returncode, 0, result.stderr)
        for row in rows:
            self.assertEqual(row.indegree(), graph.indegree())
            self.assertEqual(row.outdegree(), graph.outdegree())
            self.assertTrue(row.is_simple())

    def test_invalid_count_yields_product_error(self):
        result, product, _ = self.invoke([ig.Graph.Ring(4)], count=0)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("count must be a positive integer.", product["errors"])

    def test_default_is_100_per_graph(self):
        result, _, rows = self.invoke([ig.Graph.Ring(4)])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(rows), 100)


if __name__ == "__main__":
    unittest.main()
