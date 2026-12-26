import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from lib.network_checkpoint import (
    CHECKPOINT_FILENAME,
    load_network_checkpoint,
    load_state_dict,
    save_network_checkpoint,
)


class NetworkCheckpointTests(unittest.TestCase):
    def test_round_trip_state_dict(self):
        torch.manual_seed(0)
        source = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3), nn.ReLU(), nn.Linear(3, 2))
        source.train()
        source(torch.randn(5, 4))
        source.eval()
        target = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3), nn.ReLU(), nn.Linear(3, 2))
        target.eval()

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / CHECKPOINT_FILENAME
            returned = save_network_checkpoint(source, path)
            loaded = load_state_dict(path)
            load_network_checkpoint(target, path)

            self.assertEqual(list(returned.keys()), list(loaded.keys()))
            for key in returned:
                self.assertTrue(torch.equal(returned[key], loaded[key]))

            x = torch.randn(5, 4)
            with torch.no_grad():
                self.assertTrue(torch.equal(source(x), target(x)))

    def test_rejects_non_state_dict(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / CHECKPOINT_FILENAME
            torch.save({"weight": "not a tensor"}, path)
            with self.assertRaises(ValueError):
                load_state_dict(path)


if __name__ == "__main__":
    unittest.main()
