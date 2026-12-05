"""Idempotent job queue: ``carom-queue jobs.txt --max-parallel 4``.

Each non-comment line is a shell-style command, usually ``carom-train ... tag=<id>``. A line
whose ``tag=<id>`` already has a finished run (``runs/<id>_*/final.pt``) is skipped, so
re-launching resumes the queue. Each job logs to ``<log-dir>/<tag>.log``, and
``<log-dir>/status.json`` lists the pending, running, done and failed jobs.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import json
import logging
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import IO

logger = logging.getLogger(__name__)
_TAG = re.compile(r"\btag=(\S+)")  # the tag=<id> override of a job line


def job_tag(line: str) -> str:
    """The ``tag=`` value of a job line (or the line itself when untagged)."""
    match = _TAG.search(line)
    return match.group(1) if match else line


def is_finished(tag: str, runs_root: Path) -> bool:
    """True if some run directory for ``tag`` (``<tag>_<timestamp>``, so ``E10_omni`` does not
    claim ``E10_omni_fan``'s runs) holds a final policy."""
    for run_dir in Path(runs_root).glob(f"{tag}_[0-9]*"):
        if (run_dir / "final.pt").exists():
            return True
    return False


def pending_jobs(lines: list[str], runs_root: Path) -> list[str]:
    """Job lines that still need to run: not blank, not a ``#`` comment, not finished."""
    jobs = []
    for line in lines:
        job = line.strip()
        if not job or job.startswith("#"):  # a blank line or a comment
            continue
        if not is_finished(job_tag(job), runs_root):
            jobs.append(job)
    return jobs


def pick_gpu(gpus: list[str], busy: list[str]) -> str | None:
    """The GPU in ``gpus`` running the fewest of the ``busy`` jobs (first wins ties)."""
    if not gpus:
        return None

    def load(gpu: str) -> tuple[int, int]:
        """Sort key: the number of busy jobs on ``gpu``, then its place in ``gpus``."""
        return (busy.count(gpu), gpus.index(gpu))

    return min(gpus, key=load)


def _job_tags(jobs: list[str]) -> list[str]:
    """The tag of each job line, in order."""
    tags = []
    for job in jobs:
        tags.append(job_tag(job))
    return tags


def _busy_gpus(running: dict[str, tuple[subprocess.Popen[bytes], IO[str]]],
               gpu_of: dict[str, str]) -> list[str]:
    """The GPUs of the running jobs that were given one, in the order the jobs started."""
    busy = []
    for running_tag in running:
        if running_tag in gpu_of:
            busy.append(gpu_of[running_tag])
    return busy


def _start_job(line: str, tag: str, log_dir: Path,
               gpu: str | None) -> tuple[subprocess.Popen[bytes], IO[str]]:
    """Launch one job line, its output going to ``<log_dir>/<tag>.log``.

    Args:
        line: The job's shell-style command.
        tag: The job's tag, which names its log file.
        log_dir: Folder of the job logs.
        gpu: The CUDA device the job may see (None: the job inherits the environment).

    Returns:
        The job's process and its open log file.
    """
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", tag)  # the tag as a file name
    log_file = (log_dir / f"{safe_name}.log").open("w")
    env: dict[str, str] | None = None
    if gpu is not None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = gpu
    process = subprocess.Popen(shlex.split(line), stdout=log_file, stderr=subprocess.STDOUT,
                               env=env)
    return process, log_file


def run_queue(
    lines: list[str], runs_root: Path, log_dir: Path, max_parallel: int = 4, poll: float = 10.0,
    gpus: list[str] | None = None,
) -> dict[str, list[str]]:
    """Run pending jobs with at most ``max_parallel`` concurrently; return final status.

    With ``gpus`` (CUDA device ids), each job gets ``CUDA_VISIBLE_DEVICES`` set to the device
    running the fewest jobs, so one queue spreads over several GPUs.

    Args:
        lines: Job lines; blank lines, comments and finished jobs are skipped.
        runs_root: Folder of the run directories, to find finished jobs.
        log_dir: Gets one ``<tag>.log`` per job and ``status.json``.
        max_parallel: Number of jobs running at once.
        poll: Seconds between checks on the running jobs.
        gpus: CUDA device ids to spread the jobs over (none: the jobs inherit the environment).

    Returns:
        Job tags by state: ``pending``, ``running``, ``done`` (exit code 0) and ``failed``.
    """
    gpus = list(gpus or [])
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    pending = pending_jobs(lines, runs_root)
    running: dict[str, tuple[subprocess.Popen[bytes], IO[str]]] = {}  # tag -> (process, log)
    gpu_of: dict[str, str] = {}  # tag -> the GPU the job was given
    status: dict[str, list[str]] = {"pending": _job_tags(pending), "running": [], "done": [],
                                    "failed": []}
    while pending or running:
        # 1. start jobs while there are free slots
        while pending and len(running) < max_parallel:
            line = pending.pop(0)
            tag = job_tag(line)
            gpu = pick_gpu(gpus, _busy_gpus(running, gpu_of))
            if gpu is not None:
                gpu_of[tag] = gpu
            running[tag] = _start_job(line, tag, log_dir, gpu)
            logger.info("started %s%s", tag, f" on GPU {gpu}" if gpu is not None else "")
        # 2. collect the jobs that have exited
        for tag, process_and_log in list(running.items()):
            proc, job_log = process_and_log
            exit_code = proc.poll()
            if exit_code is None:  # still running
                continue
            job_log.close()
            del running[tag]
            if exit_code == 0:
                status["done"].append(tag)
            else:
                status["failed"].append(tag)
            logger.info("%s finished with code %d", tag, exit_code)
        # 3. write the status file, then wait before checking again
        status["pending"] = _job_tags(pending)
        status["running"] = list(running)
        (log_dir / "status.json").write_text(json.dumps(status, indent=2))
        if pending or running:
            time.sleep(poll)
    return status


def main(argv: list[str] | None = None) -> None:
    """Run the jobs of the given files until every one has finished."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path, nargs="+")
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--log-dir", type=Path, default=Path("runs/queue_logs"))
    parser.add_argument("--poll", type=float, default=10.0)
    parser.add_argument("--gpus", default="",
                        help="comma-separated CUDA device ids to spread jobs over (e.g. 0,1,2,3)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    lines: list[str] = []  # the lines of every job file, in order
    for job_file in args.jobs:
        lines += job_file.read_text().splitlines()
    gpus = []
    for part in args.gpus.split(","):
        if part.strip():
            gpus.append(part.strip())
    status = run_queue(lines, args.runs_root, args.log_dir, args.max_parallel, args.poll, gpus)
    logger.info("queue finished: %d done, %d failed", len(status["done"]), len(status["failed"]))


if __name__ == "__main__":
    main()
