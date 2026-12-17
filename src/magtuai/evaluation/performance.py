"""Measure explicit processes during a local CPU run; no process discovery."""

import argparse
import csv
from math import isfinite
from pathlib import Path
from time import monotonic, sleep


def resident_bytes(pid: int) -> int:
    import sys

    if sys.platform.startswith("linux"):
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
        raise OSError("VmRSS unavailable")
    if sys.platform == "win32":
        import ctypes as c
        from ctypes import wintypes as w

        class Counters(c.Structure):
            _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD)] + [
                (name, c.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage")]

        kernel = c.WinDLL("kernel32", use_last_error=True)
        psapi = c.WinDLL("psapi", use_last_error=True)
        kernel.OpenProcess.argtypes = (w.DWORD, w.BOOL, w.DWORD)
        kernel.OpenProcess.restype = w.HANDLE
        kernel.CloseHandle.argtypes = (w.HANDLE,)
        psapi.GetProcessMemoryInfo.argtypes = (w.HANDLE, c.POINTER(Counters), w.DWORD)
        psapi.GetProcessMemoryInfo.restype = w.BOOL
        handle = kernel.OpenProcess(0x0400 | 0x0010, False, pid)
        if not handle:
            raise c.WinError(c.get_last_error())
        try:
            counters = Counters()
            counters.cb = c.sizeof(counters)
            if not psapi.GetProcessMemoryInfo(handle, c.byref(counters), counters.cb):
                raise c.WinError(c.get_last_error())
            return counters.WorkingSetSize
        finally:
            kernel.CloseHandle(handle)
    raise NotImplementedError("RSS sampling supports Linux and Windows")


def sample(pids, output, interval, duration):
    if (not pids or len(set(pids)) != len(pids) or min(pids) < 1
            or not isfinite(interval) or interval < .05 or not isfinite(duration) or duration <= 0):
        raise ValueError("Provide unique positive PIDs, interval >= .05 s and finite duration")
    peak, samples = None, 0
    start = monotonic()
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["elapsed_s", *(f"pid_{pid}_bytes" for pid in pids), "sum_bytes"])
        while (now := monotonic()) - start < duration:
            vals = []
            for pid in pids:
                try:
                    vals.append(resident_bytes(pid))
                except OSError:
                    vals.append(None)
            total = sum(vals) if None not in vals else None
            if total is not None:
                peak = total if peak is None else max(peak, total)
                samples += 1
            writer.writerow([round(now - start, 3), *vals, total])
            stream.flush()
            sleep(min(interval, max(0, duration - (monotonic() - start))))
    return peak, samples


def main():
    parser = argparse.ArgumentParser(description="Сэмплирование RAM: только явно указанные PID")
    parser.add_argument("--pid", type=int, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--interval", type=float, default=.25)
    args = parser.parse_args()
    try:
        peak, n = sample(args.pid, args.output, args.interval, args.duration)
    except (OSError, ValueError, NotImplementedError) as exc:
        parser.exit(2, f"{exc}\n")
    print(f"peak_sampled_bytes={peak if peak is not None else 'n/a'} complete_samples={n}")


if __name__ == "__main__":
    main()
