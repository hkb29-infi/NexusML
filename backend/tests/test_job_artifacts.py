import asyncio
import io
import tempfile
import unittest
import uuid
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from backend.api.routes import jobs as jobs_route


class JobArtifactDownloadTests(unittest.TestCase):
    def test_archive_contains_only_checkpoints_and_output_files(self):
        job_id = uuid.uuid4()
        user_id = uuid.uuid4()
        temp_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temp_directory.cleanup)
        artifact_root = Path(temp_directory.name)
        job_dir = artifact_root / str(job_id)
        job_dir.mkdir()
        (job_dir / "checkpoints").mkdir()
        (job_dir / "output").mkdir()
        (job_dir / "config.json").write_text("{}", encoding="utf-8")
        (job_dir / "checkpoints" / "checkpoint_epoch_1.pt").write_bytes(b"checkpoint")
        (job_dir / "output" / "final_model.pt").write_bytes(b"model")
        job = SimpleNamespace(id=job_id, user_id=user_id, status="completed")

        with patch.object(jobs_route.job_service, "get_job", return_value=job):
            with patch.object(jobs_route, "JOB_ARTIFACTS_ROOT", artifact_root):
                response = jobs_route.download_job_artifacts(
                    job_id,
                    db=None,
                    current_user=SimpleNamespace(id=user_id),
                )

        async def read_response():
            return b"".join([chunk async for chunk in response.body_iterator])

        archive_bytes = asyncio.run(read_response())
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            self.assertEqual(
                set(archive.namelist()),
                {"checkpoints/checkpoint_epoch_1.pt", "output/final_model.pt"},
            )

    def test_artifacts_are_not_available_while_job_is_running(self):
        job_id = uuid.uuid4()
        user_id = uuid.uuid4()
        job = SimpleNamespace(id=job_id, user_id=user_id, status="running")

        with patch.object(jobs_route.job_service, "get_job", return_value=job):
            with self.assertRaises(HTTPException) as raised:
                jobs_route.download_job_artifacts(
                    job_id,
                    db=None,
                    current_user=SimpleNamespace(id=user_id),
                )

        self.assertEqual(raised.exception.status_code, 409)

    def test_artifacts_are_not_exposed_to_another_user(self):
        job_id = uuid.uuid4()
        job = SimpleNamespace(id=job_id, user_id=uuid.uuid4(), status="completed")

        with patch.object(jobs_route.job_service, "get_job", return_value=job):
            with self.assertRaises(HTTPException) as raised:
                jobs_route.download_job_artifacts(
                    job_id,
                    db=None,
                    current_user=SimpleNamespace(id=uuid.uuid4()),
                )

        self.assertEqual(raised.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
