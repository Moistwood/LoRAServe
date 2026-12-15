"""Training worker: claims queued fine-tuning jobs and runs them (M5).

Run as a separate process::

    python -m engine.server.training_worker [--once]

The worker leases a job with ``SELECT ... FOR UPDATE SKIP LOCKED`` and keeps
``heartbeat_at`` fresh while a training subprocess runs. A job whose heartbeat
is older than ``training_lease_seconds`` is recovered by the next claim (and
retried up to ``max_training_attempts``). Cancellation is cooperative: the API
sets ``cancel_requested`` and the worker kills the subprocess tree.

Pipeline for one attempt:

1. launch ``training.train_lora`` with a spec JSON in a per-attempt workdir;
2. read ``metrics.json`` and register the artifact as a PENDING_EVAL adapter;
3. launch ``training.evaluate_lora`` on a held-out split;
4. store the eval run and set the adapter ACTIVE (passed) or REJECTED;
5. finish the job SUCCEEDED with training+eval metrics.

Any failure marks the attempt failed: the job is requeued until attempts are
exhausted and then becomes FAILED.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from engine.server.config import ServerSettings
from engine.server.db import Database

logger = logging.getLogger("loraserve.training_worker")

_REPO_ROOT = Path(__file__).resolve().parents[2]


class TrainingCancelled(Exception):
    """The job was cancelled while its subprocess was running."""


class TrainingAttemptLost(Exception):
    """This worker no longer owns the job attempt (lease was reclaimed)."""


class TrainingError(Exception):
    """A training/eval attempt failed with a message safe to persist."""


def _terminate_process(proc: subprocess.Popen[bytes]) -> None:
    """Kill a subprocess and its children, cross-platform, best effort."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
    except Exception:  # noqa: BLE001, S110 - always fall back to proc.kill
        pass
    try:
        proc.kill()
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:  # pragma: no cover - defensive
        pass


def _read_progress(path: Path) -> float | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return float(data["progress"])
    except Exception:  # noqa: BLE001 - progress is best effort
        return None


def _tail_log(path: Path, limit: int = 2000) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-limit:].strip()


class TrainingWorker:
    """Processes queued training jobs one at a time."""

    DEFAULT_TRAIN_COMMAND = (
        sys.executable,
        "-m",
        "training.train_lora",
        "--spec",
        "{spec}",
    )
    DEFAULT_EVAL_COMMAND = (
        sys.executable,
        "-m",
        "training.evaluate_lora",
        "--spec",
        "{spec}",
    )

    def __init__(
        self,
        db: Database,
        settings: ServerSettings,
        *,
        train_command: list[str] | tuple[str, ...] | None = None,
        eval_command: list[str] | tuple[str, ...] | None = None,
        lease_seconds: float | None = None,
        poll_interval: float | None = None,
        max_attempts: int | None = None,
        heartbeat_interval: float | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.train_command = list(train_command or self.DEFAULT_TRAIN_COMMAND)
        self.eval_command = list(eval_command or self.DEFAULT_EVAL_COMMAND)
        self.lease_seconds = float(
            lease_seconds if lease_seconds is not None else settings.training_lease_seconds
        )
        self.poll_interval = float(
            poll_interval if poll_interval is not None else settings.training_poll_interval
        )
        self.max_attempts = int(
            max_attempts if max_attempts is not None else settings.max_training_attempts
        )
        self.heartbeat_interval = float(
            heartbeat_interval
            if heartbeat_interval is not None
            else settings.training_heartbeat_interval
        )

    # ------------------------------------------------------------------ helpers
    def _workdir(self, job_id: uuid.UUID, attempt: int) -> Path:
        return (
            Path(self.settings.training_runs_dir).resolve()
            / f"job-{job_id}-attempt-{attempt}"
        )

    def _adapter_output_dir(self, job: dict[str, Any], workdir: Path) -> Path:
        entry = job.get("adapter_name") or f"adapter-{job['id']}"
        return (workdir / "adapter" / str(entry)).resolve()

    async def _run_monitored(
        self,
        argv: list[str],
        *,
        label: str,
        workdir: Path,
        job_id: uuid.UUID,
        attempts: int,
        progress_path: Path | None = None,
    ) -> int:
        """Run a subprocess while heartbeating and watching for cancellation.

        Raises TrainingCancelled / TrainingAttemptLost as needed; returns the
        process exit code otherwise.
        """
        log_path = workdir / f"{label}.log"
        workdir.mkdir(parents=True, exist_ok=True)
        kill_group = os.name != "nt"
        # subprocess.Popen + a polling thread works on every asyncio loop
        # implementation, including the SelectorEventLoop that psycopg forces
        # on Windows (where asyncio subprocesses are unavailable).
        with open(log_path, "wb") as log_file:  # noqa: ASYNC230 - small local log file
            proc = await asyncio.to_thread(
                subprocess.Popen,
                argv,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                cwd=str(_REPO_ROOT),
                start_new_session=kill_group,
            )
            last_heartbeat = time.monotonic()
            last_progress: float | None = None
            try:
                while True:
                    try:
                        returncode = await asyncio.to_thread(
                            proc.wait, self.poll_interval
                        )
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    now = time.monotonic()
                    if now - last_heartbeat >= self.heartbeat_interval:
                        ok = await self.db.heartbeat_training_job(job_id, attempts)
                        if not ok:
                            await asyncio.to_thread(_terminate_process, proc)
                            raise TrainingAttemptLost(
                                f"job {job_id} attempt {attempts} is no longer owned"
                            )
                        last_heartbeat = now
                    if await self.db.is_training_cancel_requested(job_id, attempts):
                        await asyncio.to_thread(_terminate_process, proc)
                        raise TrainingCancelled(f"job {job_id} cancelled during {label}")
                    if progress_path is not None:
                        progress = _read_progress(progress_path)
                        if progress is not None and progress != last_progress:
                            last_progress = progress
                            await self.db.update_training_progress(
                                job_id, progress, attempts
                            )
            except BaseException:
                # Never leave an orphaned subprocess behind on any error path.
                _terminate_process(proc)
                raise
        return int(returncode)

    async def _execute_subprocess(
        self,
        argv: list[str],
        *,
        label: str,
        workdir: Path,
        log_limit: int = 2000,
    ) -> None:
        """Run a short subprocess to completion (used for manual re-evaluation)."""
        workdir.mkdir(parents=True, exist_ok=True)
        log_path = workdir / f"{label}.log"
        with open(log_path, "wb") as log_file:  # noqa: ASYNC230 - small local log file
            proc = await asyncio.to_thread(
                subprocess.Popen,
                argv,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                cwd=str(_REPO_ROOT),
            )
            try:
                rc = await asyncio.to_thread(proc.wait)
            except BaseException:
                _terminate_process(proc)
                raise
            if rc != 0:
                tail = _tail_log(log_path, log_limit)
                raise TrainingError(
                    f"{label} exited with code {rc}: {tail or 'no output'}"
                )

    def _command(self, template: list[str], spec_path: Path) -> list[str]:
        return [part.replace("{spec}", str(spec_path)) for part in template]

    # -------------------------------------------------------------------- job run
    async def run_once(self) -> dict[str, Any] | None:
        """Claim and process at most one QUEUED job. Returns the finished row.

        Returns None when the queue is empty. The returned row may be None-ish
        for cancelled jobs too (finished CANCELLED rows are returned).
        """
        job = await self.db.claim_training_job(
            lease_seconds=self.lease_seconds, max_attempts=self.max_attempts
        )
        if job is None:
            return None
        job_id = job["id"]
        attempts = int(job["attempts"])
        workdir = self._workdir(job_id, attempts)
        shutil.rmtree(workdir, ignore_errors=True)
        workdir.mkdir(parents=True, exist_ok=True)
        try:
            finished = await self._run_job(job, workdir)
            return finished
        except TrainingCancelled:
            logger.info("training job %s cancelled", job_id)
            return await self.db.finish_training_job(
                job_id,
                status="CANCELLED",
                error="cancelled",
                expected_attempts=attempts,
            )
        except TrainingAttemptLost:
            logger.warning("lost ownership of training job %s attempt %s", job_id, attempts)
            return None
        except TrainingError as exc:
            logger.warning("training job %s attempt %s failed: %s", job_id, attempts, exc)
            return await self.db.fail_training_attempt(
                job_id,
                error=str(exc)[:2000],
                max_attempts=self.max_attempts,
                expected_attempts=attempts,
            )
        except Exception as exc:
            logger.exception("unexpected error in training job %s", job_id)
            return await self.db.fail_training_attempt(
                job_id,
                error=f"{type(exc).__name__}: {exc}"[:2000],
                max_attempts=self.max_attempts,
                expected_attempts=attempts,
            )

    async def _run_job(
        self, job: dict[str, Any], workdir: Path
    ) -> dict[str, Any] | None:
        job_id = job["id"]
        tenant_id = job["tenant_id"]
        attempts = int(job["attempts"])
        hyperparams = job.get("hyperparams") or job.get("config") or {}
        dataset = await self.db.get_dataset(tenant_id, job["dataset_id"])
        if dataset is None:
            raise TrainingError("dataset for this job no longer exists")
        dataset_path = Path(dataset["storage_path"])
        if not dataset_path.is_absolute():
            dataset_path = (_REPO_ROOT / dataset_path).resolve()
        if not dataset_path.exists():
            raise TrainingError(f"dataset file is missing: {dataset_path}")

        adapter_dir = self._adapter_output_dir(job, workdir)
        progress_path = workdir / "progress.json"
        train_spec = {
            "job_id": str(job_id),
            "dataset_path": str(dataset_path),
            "output_dir": str(adapter_dir),
            "base_model": job["base_model"],
            "adapter_name": job["adapter_name"],
            "hyperparams": hyperparams,
            "progress_path": str(progress_path),
        }
        train_spec_path = workdir / "train_spec.json"
        train_spec_path.write_text(json.dumps(train_spec), encoding="utf-8")
        rc = await self._run_monitored(
            self._command(self.train_command, train_spec_path),
            label="train",
            workdir=workdir,
            job_id=job_id,
            attempts=attempts,
            progress_path=progress_path,
        )
        if rc != 0:
            tail = _tail_log(workdir / "train.log")
            raise TrainingError(
                f"training subprocess exited with code {rc}: {tail or 'no output'}"
            )
        metrics: dict[str, Any] = {}
        metrics_path = adapter_dir / "metrics.json"
        if metrics_path.exists():
            try:
                loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    metrics = loaded
            except (OSError, json.JSONDecodeError) as exc:
                raise TrainingError(f"invalid training metrics.json: {exc}") from exc
        if not (adapter_dir / "adapter_config.json").exists():
            raise TrainingError(
                f"training produced no PEFT adapter at {adapter_dir}"
            )

        adapter = await self.db.create_adapter(
            tenant_id=tenant_id,
            name=job["adapter_name"],
            base_model=job["base_model"],
            artifact_path=str(adapter_dir),
            rank=int(hyperparams.get("rank", 8)),
        )
        if adapter is None:
            raise TrainingError("tenant for this job no longer exists")
        adapter_id = adapter["id"]

        eval_spec = {
            "job_id": str(job_id),
            "adapter_dir": str(adapter_dir),
            "base_model": job["base_model"],
            "dataset_path": str(dataset_path),
            "output_path": str(workdir / "eval.json"),
            "threshold": float(self.settings.eval_threshold),
            "max_seq_len": int(hyperparams.get("max_seq_len", 1024)),
            "seed": int(hyperparams.get("seed", 0)),
        }
        eval_spec_path = workdir / "eval_spec.json"
        eval_spec_path.write_text(json.dumps(eval_spec), encoding="utf-8")
        rc = await self._run_monitored(
            self._command(self.eval_command, eval_spec_path),
            label="eval",
            workdir=workdir,
            job_id=job_id,
            attempts=attempts,
        )
        if rc != 0:
            tail = _tail_log(workdir / "eval.log")
            raise TrainingError(
                f"evaluation subprocess exited with code {rc}: {tail or 'no output'}"
            )
        eval_result = self._read_eval_result(workdir / "eval.json")
        score = float(eval_result["score"])
        passed = bool(eval_result["passed"])
        eval_metrics = eval_result.get("metrics")
        if not isinstance(eval_metrics, dict):
            eval_metrics = {}
        eval_metrics = {**eval_metrics, "score": score, "passed": passed}
        eval_run = await self.db.add_eval_run(
            tenant_id=tenant_id,
            adapter_id=adapter_id,
            dataset_path=str(dataset_path),
            metrics=eval_metrics,
            passed=passed,
        )
        await self.db.set_adapter_status(
            tenant_id, adapter_id, "ACTIVE" if passed else "REJECTED"
        )
        combined = {
            **metrics,
            "eval": eval_metrics,
            "score": score,
            "passed": passed,
            "adapter_id": str(adapter_id),
            "eval_run_id": str(eval_run["id"]),
        }
        return await self.db.finish_training_job(
            job_id,
            status="SUCCEEDED",
            metrics=combined,
            result_adapter_id=adapter_id,
            expected_attempts=attempts,
        )

    @staticmethod
    def _read_eval_result(path: Path) -> dict[str, Any]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TrainingError(f"evaluation produced no valid result: {exc}") from exc
        if not isinstance(data, dict) or "score" not in data:
            raise TrainingError("evaluation result is missing 'score'")
        try:
            float(data["score"])
        except (TypeError, ValueError) as exc:
            raise TrainingError("evaluation score is not a number") from exc
        data["passed"] = bool(data.get("passed", False))
        return data

    # -------------------------------------------------------------- manual eval
    async def evaluate_adapter(
        self,
        adapter: dict[str, Any],
        dataset: dict[str, Any],
    ) -> dict[str, Any]:
        """Re-run evaluation for an existing adapter version (API endpoint).

        Writes an eval run and updates the adapter status (ACTIVE when passed,
        REJECTED otherwise). Returns the stored eval run row.
        """
        workdir = (
            Path(self.settings.training_runs_dir).resolve()
            / f"eval-{adapter['id']}-{uuid.uuid4().hex[:8]}"
        )
        dataset_path = Path(dataset["storage_path"])
        if not dataset_path.is_absolute():
            dataset_path = (_REPO_ROOT / dataset_path).resolve()
        if not dataset_path.exists():
            raise TrainingError(f"dataset file is missing: {dataset_path}")
        eval_spec = {
            "adapter_dir": str(adapter["artifact_path"]),
            "base_model": adapter["base_model"],
            "dataset_path": str(dataset_path),
            "output_path": str(workdir / "eval.json"),
            "threshold": float(self.settings.eval_threshold),
        }
        workdir.mkdir(parents=True, exist_ok=True)
        eval_spec_path = workdir / "eval_spec.json"
        eval_spec_path.write_text(json.dumps(eval_spec), encoding="utf-8")
        await self._execute_subprocess(
            self._command(self.eval_command, eval_spec_path),
            label="eval",
            workdir=workdir,
        )
        result = self._read_eval_result(workdir / "eval.json")
        passed = bool(result["passed"])
        metrics = result.get("metrics")
        if not isinstance(metrics, dict):
            metrics = {}
        metrics = {**metrics, "score": float(result["score"]), "passed": passed}
        eval_run = await self.db.add_eval_run(
            tenant_id=adapter["tenant_id"],
            adapter_id=adapter["id"],
            dataset_path=str(dataset_path),
            metrics=metrics,
            passed=passed,
        )
        await self.db.set_adapter_status(
            adapter["tenant_id"],
            adapter["id"],
            "ACTIVE" if passed else "REJECTED",
        )
        return eval_run

    # ------------------------------------------------------------------- daemon
    async def run_forever(self, stop_event: asyncio.Event | None = None) -> None:
        stop = stop_event or asyncio.Event()
        while not stop.is_set():
            try:
                finished = await self.run_once()
            except Exception:
                logger.exception("training worker iteration failed")
                finished = object()  # type: ignore[assignment]
            if finished is None:
                try:
                    await asyncio.wait_for(stop.wait(), timeout=self.poll_interval)
                except asyncio.TimeoutError:
                    pass
            elif stop.is_set():
                break


async def _main_async(once: bool) -> int:
    settings = ServerSettings()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    db = Database(settings.database_url, min_size=1, max_size=4)
    await db.connect()
    worker = TrainingWorker(db, settings)
    try:
        if once:
            finished = await worker.run_once()
            if finished is not None:
                print(json.dumps({"id": str(finished["id"]), "status": finished["status"]}))
            return 0
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        if os.name != "nt":
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    loop.add_signal_handler(sig, stop.set)
                except NotImplementedError:  # pragma: no cover
                    pass
        await worker.run_forever(stop)
        return 0
    finally:
        await db.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LoRAServe training worker")
    parser.add_argument(
        "--once", action="store_true", help="process at most one job and exit"
    )
    args = parser.parse_args(argv)
    if os.name == "nt":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    return asyncio.run(_main_async(args.once))


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())
