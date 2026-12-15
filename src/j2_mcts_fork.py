"""Linux process isolation for branches of a live Libsumo episode."""

import argparse
import os
from pathlib import Path
import pickle
import select
import signal
import sys
from time import perf_counter


class ForkDeadline(TimeoutError):
    """The episode's existing wall-clock deadline expired in a branch."""


def require_single_thread():
    if sys.platform != "linux" or len(list(Path("/proc/self/task").iterdir())) != 1:
        raise RuntimeError("Libsumo fork requires a single native thread on Linux")


def bootstrap_affinity():
    """Keep NumPy's import-time native pool single-threaded for the fork CLI."""
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        return None
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--replay-backend")
    args, _ = parser.parse_known_args()
    if args.replay_backend != "fork":
        return None
    require_single_thread()
    affinity = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {min(affinity)})
    return affinity


def load_libsumo():
    try:
        import libsumo
    except ImportError as exc:
        raise RuntimeError("The fork backend requires the Libsumo 1.18.0 Python binding") from exc
    if libsumo.getVersion()[1] != "SUMO 1.18.0":
        raise RuntimeError(f"Expected Libsumo 1.18.0, got {libsumo.getVersion()[1]}")
    return libsumo


def restore_affinity(affinity):
    try:
        load_libsumo()
    finally:
        os.sched_setaffinity(0, affinity)
    require_single_thread()


def episode_writers(directory):
    """Only known episode files may be inherited as writable handles."""
    directory = directory.resolve()
    writers = []
    for entry in Path("/proc/self/fd").iterdir():
        fd = int(entry.name)
        if fd < 3:
            continue
        try:
            target = os.readlink(entry)
            info = Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines()
        except FileNotFoundError:
            continue
        if target.startswith(("pipe:", "socket:", "anon_inode:")):
            raise RuntimeError(f"Unexpected inherited IPC descriptor: {fd} ({target})")
        flags = next(int(line.split()[1], 8) for line in info if line.startswith("flags:"))
        if flags & os.O_ACCMODE != os.O_RDONLY:
            if not Path(target).is_relative_to(directory):
                raise RuntimeError(f"Unexpected inherited writer: {fd} ({target})")
            writers.append(fd)
    return writers


class ForkRollouts:
    """Run and reap a single child at a time, carrying only branch results back."""

    def __init__(self, live, directory):
        self.live = live
        self.directory = Path(directory)
        self.writers = None
        self.started = 0
        self.reaped = 0
        self.failed = 0
        self.child_peak_rss_kib = 0
        self.ready_seconds = []
        self.overhead_seconds = []
        self.batch_count = 0
        self.peak_inflight = 0

    def run(self, evaluate, deadline):
        require_single_thread()
        if self.writers is None:
            self.writers = episode_writers(self.directory)
        read_fd, write_fd = os.pipe()
        started = perf_counter()
        try:
            pid = os.fork()
        except BaseException:
            os.close(read_fd)
            os.close(write_fd)
            raise
        if pid == 0:
            os.close(read_fd)
            self._child(write_fd, evaluate)

        self.started += 1
        os.close(write_fd)
        try:
            chunks = []
            while True:
                if deadline is not None:
                    remaining = deadline - perf_counter()
                    if remaining <= 0 or not select.select([read_fd], [], [], remaining)[0]:
                        raise ForkDeadline("Episode deadline expired while waiting for a forked branch")
                chunk = os.read(read_fd, 65536)
                if not chunk:
                    break
                chunks.append(chunk)
        except BaseException:
            self.failed += 1
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
        finally:
            os.close(read_fd)
            _, status, usage = os.wait4(pid, 0)
            self.reaped += 1
            self.child_peak_rss_kib = max(self.child_peak_rss_kib, usage.ru_maxrss)
        if not chunks:
            self.failed += 1
            raise RuntimeError(f"Forked branch returned no result (wait status {status})")
        result, error, ready, evaluated = pickle.loads(b"".join(chunks))
        if status != 0 or error:
            self.failed += 1
            raise RuntimeError(error or f"Forked branch failed (wait status {status})")
        self.ready_seconds.append(ready - started)
        self.overhead_seconds.append(perf_counter() - started - evaluated)
        return result

    def run_many(self, evaluations, deadline):
        """Fork independent evaluations and return results in submission order."""
        evaluations = tuple(evaluations)
        if not 1 <= len(evaluations) <= 8:
            raise ValueError("Expected one to eight independent evaluations")
        if len(evaluations) == 1:
            return [self.run(evaluations[0], deadline)]
        require_single_thread()
        if self.writers is None:
            self.writers = episode_writers(self.directory)
        self.batch_count += 1
        # The parent drains all pipes as they become readable, including large results.
        pending = {}
        results = [None] * len(evaluations)
        try:
            for index, evaluate in enumerate(evaluations):
                if deadline is not None and perf_counter() >= deadline:
                    raise ForkDeadline("Episode deadline expired while starting a fork batch")
                read_fd, write_fd = os.pipe()
                started = perf_counter()
                try:
                    pid = os.fork()
                except BaseException:
                    os.close(read_fd)
                    os.close(write_fd)
                    raise
                if pid == 0:
                    try:
                        for fd in (*pending, read_fd):
                            os.close(fd)
                        self._child(write_fd, evaluate)
                    finally:
                        os._exit(1)
                pending[read_fd] = (pid, started, index, bytearray())
                self.started += 1
                self.peak_inflight = max(self.peak_inflight, len(pending))
                os.close(write_fd)
            while pending:
                remaining = None if deadline is None else deadline - perf_counter()
                if remaining is not None and remaining <= 0:
                    raise ForkDeadline("Episode deadline expired while waiting for a fork batch")
                readable, _, _ = select.select(list(pending), [], [], remaining)
                if not readable:
                    raise ForkDeadline("Episode deadline expired while waiting for a fork batch")
                for fd in readable:
                    pid, started, index, data = pending[fd]
                    chunk = os.read(fd, 65536)
                    if chunk:
                        data.extend(chunk)
                        continue
                    _, status, usage = os.wait4(pid, 0)
                    self.reaped += 1
                    self.child_peak_rss_kib = max(self.child_peak_rss_kib, usage.ru_maxrss)
                    del pending[fd]
                    os.close(fd)
                    try:
                        if not data:
                            raise RuntimeError(f"Forked branch returned no result (wait status {status})")
                        result, error, ready, evaluated = pickle.loads(data)
                        if status != 0 or error:
                            raise RuntimeError(error or f"Forked branch failed (wait status {status})")
                    except (ValueError, EOFError, pickle.UnpicklingError, RuntimeError) as exc:
                        self.failed += 1
                        raise RuntimeError(f"Forked batch result {index}: {exc}") from exc
                    results[index] = result
                    self.ready_seconds.append(ready - started)
                    self.overhead_seconds.append(perf_counter() - started - evaluated)
        finally:
            # Also reap siblings if spawning, evaluation or decoding failed.
            for pid, _, _, _ in pending.values():
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            for fd, (pid, _, _, _) in pending.items():
                os.close(fd)
                _, _, usage = os.wait4(pid, 0)
                self.reaped += 1
                self.failed += 1
                self.child_peak_rss_kib = max(self.child_peak_rss_kib, usage.ru_maxrss)
        return results

    def _isolate_child(self):
        if self.writers:
            null = os.open(os.devnull, os.O_WRONLY)
            try:
                for fd in self.writers:
                    os.dup2(null, fd)
            finally:
                os.close(null)
        # Real-driving telemetry belongs exclusively to the parent.
        self.live.env._driving_recorder = None

    def _child(self, write_fd, evaluate):
        ready = perf_counter()
        try:
            self._isolate_child()
            ready = perf_counter()
            result = evaluate(self.live)
            record = (result, None, ready, perf_counter() - ready)
            code = 0
        except BaseException as exc:
            record = (None, f"{type(exc).__name__}: {exc}", ready, 0.)
            code = 1
        try:
            with os.fdopen(write_fd, "wb") as stream:
                pickle.dump(record, stream, protocol=pickle.HIGHEST_PROTOCOL)
        finally:
            os._exit(code)

    def metrics(self):
        return dict(started=self.started, reaped=self.reaped, failed=self.failed,
                    child_peak_rss_kib=self.child_peak_rss_kib, ready_seconds=self.ready_seconds,
                    overhead_seconds=self.overhead_seconds, batch_count=self.batch_count,
                    peak_inflight=max(self.peak_inflight, int(self.started > 0)))
