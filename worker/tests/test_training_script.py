import importlib.util
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from executor.main import JobExecutor

TEMPLATE_PATH = Path(__file__).parents[1] / "templates" / "pytorch_template.py"

# Runs the real training script with a tiny model and dataset in place of ResNet
# and CIFAR-10. It can send itself a signal while it trains on a given batch.
RUNNER = """
import os, runpy, sys
import torch, torchvision

signal_number, signal_batch = int(sys.argv[1]), int(sys.argv[2])
batches = 0

class TinyModel(torch.nn.Linear):
    def forward(self, data):
        global batches
        batches += 1
        if batches == signal_batch:
            os.kill(os.getpid(), signal_number)
        return super().forward(data)

class TinyDataset(torch.utils.data.Dataset):
    def __init__(self, **options):
        self.data = torch.randn(10, 4, generator=torch.Generator().manual_seed(1))
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        return self.data[index], index % 2

torch.manual_seed(0)
torchvision.models.resnet18 = lambda **options: TinyModel(4, 2)
torchvision.datasets.CIFAR10 = TinyDataset
runpy.run_path("train.py", run_name="__main__")
print("batches trained:", batches)
"""


@unittest.skipUnless(importlib.util.find_spec("torchvision"), "PyTorch is not installed")
class TrainingScriptTests(unittest.TestCase):
    """Two epochs of three batches each: 4, 4 and 2 samples."""

    def make_job(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        job_dir = Path(temporary.name)
        executor = JobExecutor.__new__(JobExecutor)
        executor.template_path = TEMPLATE_PATH
        config = {
            "model": "resnet18",
            "dataset": "cifar10",
            "epochs": 2,
            "batch_size": 4,
            "learning_rate": 0.1,
            "optimizer": "adam",
        }
        executor.generate_training_script({"id": "job-1", "config": config}, job_dir)
        (job_dir / "runner.py").write_text(RUNNER)
        return job_dir

    def train(self, job_dir, signal_number=0, signal_batch=0):
        return subprocess.run(
            [sys.executable, "runner.py", str(int(signal_number)), str(signal_batch)],
            cwd=job_dir,
            env={"WORKER_TOKEN": "test", "API_URL": "http://127.0.0.1:9"},
            capture_output=True,
            text=True,
            timeout=60,
        )

    def checkpoints(self, job_dir):
        return sorted(path.name for path in (job_dir / "checkpoints").iterdir())

    def assert_same_model_as_uninterrupted_run(self, job_dir):
        import torch

        expected_dir = self.make_job()
        self.assertEqual(self.train(expected_dir).returncode, 0)
        expected, actual = (
            torch.load(path / "output" / "final_model.pt", weights_only=True)
            for path in (expected_dir, job_dir)
        )
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name])

    def test_stopped_job_continues_where_it_was(self):
        job_dir = self.make_job()

        stopped = self.train(job_dir, signal.SIGTERM, signal_batch=2)

        self.assertEqual(stopped.returncode, 143, stopped.stderr)
        self.assertEqual(self.checkpoints(job_dir), ["checkpoint_stopped.pt"])
        self.assertFalse((job_dir / "output").exists())

        resumed = self.train(job_dir)

        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertIn("Resuming from checkpoint_stopped.pt", resumed.stdout)
        self.assertIn("batches trained: 4", resumed.stdout)
        self.assertEqual(
            self.checkpoints(job_dir), ["checkpoint_epoch_1.pt", "checkpoint_epoch_2.pt"]
        )
        self.assert_same_model_as_uninterrupted_run(job_dir)

    def test_killed_job_continues_from_its_last_epoch(self):
        job_dir = self.make_job()

        self.assertEqual(self.train(job_dir, signal.SIGKILL, signal_batch=5).returncode, -9)
        resumed = self.train(job_dir)

        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertIn("Resuming from checkpoint_epoch_1.pt", resumed.stdout)
        self.assertIn("batches trained: 3", resumed.stdout)
        self.assert_same_model_as_uninterrupted_run(job_dir)

    def test_stop_during_the_last_batch_of_an_epoch_keeps_the_epoch(self):
        job_dir = self.make_job()

        stopped = self.train(job_dir, signal.SIGTERM, signal_batch=3)

        self.assertEqual(stopped.returncode, 143, stopped.stderr)
        self.assertEqual(self.checkpoints(job_dir), ["checkpoint_epoch_1.pt"])
        self.assertIn("batches trained: 3", self.train(job_dir).stdout)

    def test_stop_during_the_very_last_batch_finishes_the_job(self):
        job_dir = self.make_job()

        finished = self.train(job_dir, signal.SIGTERM, signal_batch=6)

        self.assertEqual(finished.returncode, 0, finished.stderr)
        self.assertTrue((job_dir / "output" / "final_model.pt").exists())

    def test_unusable_checkpoints_are_skipped(self):
        import torch

        job_dir = self.make_job()
        self.train(job_dir, signal.SIGKILL, signal_batch=5)
        # Newer than the good one: one cut short, and one from before resuming existed.
        (job_dir / "checkpoints" / "checkpoint_epoch_8.pt").write_bytes(b"cut short")
        torch.save({"epoch": 8}, job_dir / "checkpoints" / "checkpoint_epoch_9.pt")

        resumed = self.train(job_dir)

        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertIn("Resuming from checkpoint_epoch_1.pt", resumed.stdout)


if __name__ == "__main__":
    unittest.main()
