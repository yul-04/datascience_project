"""Regression checks for graph propagation, held-out evaluation and CLI output."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import baseline
import lightgcn


class LightGCNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_normalized_graph_propagation_and_learning(self):
        pairs = np.array([[0, 0], [0, 1], [1, 1]], dtype=np.int64)
        graph = lightgcn.build_graph(pairs, 2, 3, torch.device("cpu"))
        expected = torch.zeros(5, 5)
        expected[0, 2] = expected[2, 0] = 2 ** -0.5
        expected[0, 3] = expected[3, 0] = 0.5
        expected[1, 3] = expected[3, 1] = 2 ** -0.5
        torch.testing.assert_close(graph.to_dense(), expected)
        model = lightgcn.LightGCN(2, 3, 2, 2, graph)
        with torch.no_grad():
            model.embedding.weight.copy_(torch.arange(10).reshape(5, 2) / 10)
        raw = model.embedding.weight.detach().clone()
        users, items = model()
        torch.testing.assert_close(torch.cat((users, items)),
                                   (raw + expected @ raw + expected @ expected @ raw) / 3)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
        triple = (torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([2, 2]))
        before = model.bpr_loss(*triple, 0.0001).item()
        for _ in range(30):
            optimizer.zero_grad()
            loss = model.bpr_loss(*triple, 0.0001)
            loss.backward()
            optimizer.step()
        self.assertLess(model.bpr_loss(*triple, 0.0001).item(), before)
        self.assertTrue(torch.isfinite(model.embedding.weight.grad).all())

    def test_negative_sampling_and_micro_recall(self):
        users = np.repeat(np.arange(3), 1000)
        known = np.array([0, 1, 2, 3, 7, 8, 9, 14], dtype=np.int64)
        negatives = lightgcn.sample_negatives(users, known, 5, np.random.default_rng(42))
        self.assertFalse(np.isin(users * 5 + negatives, known).any())
        self.assertTrue(((negatives >= 0) & (negatives < 5)).all())
        result = lightgcn.recall_at_20(
            [0, 1], [list(range(20)), list(range(1, 21))],
            {0: set(range(25)), 1: {1, 30}},
        )
        self.assertEqual(result["validation_hits"], 21)
        self.assertEqual(result["validation_denominator"], 22)
        self.assertEqual(result["recall_at_20"], 21 / 22)

    def test_baseline_train_and_submit_entry_points(self):
        with tempfile.TemporaryDirectory(prefix="lightgcn_test_") as folder:
            root = Path(folder)
            source = root / "data"
            source.mkdir()
            interactions = {user: {(user * 4 + item) % 40 for item in range(12)} for user in range(5)}
            interactions[5] = {0}
            rows = [(user, item, 5, 1700000000000)
                    for user, items in interactions.items() for item in sorted(items)]
            rows.append(rows[0])
            baseline.write_csv(source / "train.csv", ("user_id", "item_id", "rating", "timestamp"), rows)
            users = [4, 2, 5, 0, 3, 1]
            baseline.write_csv(source / "test.csv", ("user_id",), [(user,) for user in users])
            baseline.write_csv(source / "sample_submission.csv", ("user_id", "item_id"),
                               [(user, "0 1") for user in users])

            def invoke(main, arguments):
                with patch("sys.argv", ["script.py", *map(str, arguments)]), contextlib.redirect_stdout(io.StringIO()):
                    main()

            popularity = root / "popularity"
            invoke(baseline.main, ["--data-dir", source, "--output-dir", popularity])
            baseline_metrics = json.loads((popularity / "metrics.json").read_text())
            self.assertEqual(baseline_metrics["duplicate_pairs_removed"], 1)
            saved_split = popularity / "validation.csv"
            train, validation = lightgcn.load_split(interactions, saved_split, 42, 0.1)
            regenerated = baseline.split_interactions(interactions, 0.1, 42)
            self.assertEqual((train, validation), regenerated)
            graph_pairs = set(map(tuple, lightgcn.pairs_array(train).tolist()))
            self.assertFalse(graph_pairs & set(map(tuple, lightgcn.pairs_array(validation).tolist())))
            self.assertEqual(validation[5], set())

            output = root / "model"
            training_args = ["train", "--data-dir", source, "--output-dir", output,
                             "--validation-file", saved_split, "--device", "cpu",
                             "--epochs", 2, "--eval-every", 1, "--embedding-dim", 4,
                             "--layers", 2, "--batch-size", 32, "--eval-batch-size", 2]
            invoke(lightgcn.main, training_args)
            self.assertEqual((output / "validation.csv").read_bytes(), saved_split.read_bytes())
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(metrics["validation_denominator"], baseline_metrics["validation_denominator"])
            checkpoint = torch.load(output / "best.pt", weights_only=True)
            self.assertEqual(checkpoint["epoch"], metrics["best_epoch"])
            self.assertEqual(checkpoint["recall_at_20"], metrics["recall_at_20"])

            final = root / "final"
            submit_args = ["submit", "--data-dir", source, "--output-dir", final,
                           "--checkpoint", output / "best.pt", "--device", "cpu",
                           "--eval-batch-size", 2]
            invoke(lightgcn.main, submit_args)
            with (final / "submission.csv").open() as stream:
                submission = list(csv.DictReader(stream))
            self.assertEqual([int(row["user_id"]) for row in submission], users)
            for row in submission:
                items = list(map(int, row["item_id"].split()))
                self.assertEqual(len(items), 20)
                self.assertEqual(len(set(items)), 20)
                self.assertFalse(set(items) & interactions[int(row["user_id"])])
                self.assertTrue(all(0 <= item < baseline.NUM_ITEMS for item in items))
            final_model = torch.load(final / "final.pt", weights_only=True)
            self.assertIsNone(final_model["split_hash"])
            self.assertEqual(final_model["epoch"], metrics["best_epoch"])
            final_metrics = json.loads((final / "metrics.json").read_text())
            self.assertEqual(final_metrics["submission_users"], len(users))

            # Existing results must survive accidental reruns.
            original = (final / "submission.csv").read_bytes()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                invoke(lightgcn.main, submit_args)
            self.assertEqual((final / "submission.csv").read_bytes(), original)

            # Reject a checkpoint selected on a different interaction dataset.
            rows.append((0, 39, 5, 1700000000000))
            baseline.write_csv(source / "train.csv", ("user_id", "item_id", "rating", "timestamp"), rows)
            changed_args = ["submit", "--data-dir", source, "--output-dir", root / "changed",
                            "--checkpoint", output / "best.pt", "--device", "cpu"]
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                invoke(lightgcn.main, changed_args)
            self.assertFalse((root / "changed" / "submission.csv").exists())


if __name__ == "__main__":
    unittest.main()
