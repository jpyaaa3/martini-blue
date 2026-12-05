"""Keep the optional local evaluation within the laptop's background-work budget."""
import ctypes
import os
import time

_job_handle = None


def cap_windows_worker(pid, *, creation_time=None):
    """Cap only this evaluation worker and its children at 1% of host CPU cycles."""
    from ctypes import wintypes as w

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateJobObjectW
    create.argtypes = [ctypes.c_void_p, w.LPCWSTR]
    create.restype = w.HANDLE
    kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    kernel.OpenProcess.restype = w.HANDLE
    kernel.CloseHandle.argtypes = [w.HANDLE]
    kernel.IsProcessInJob.argtypes = [w.HANDLE, w.HANDLE, ctypes.POINTER(w.BOOL)]
    kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    kernel.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    kernel.QueryInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                 w.DWORD, ctypes.POINTER(w.DWORD)]
    kernel.GetProcessTimes.argtypes = [w.HANDLE] + [ctypes.POINTER(w.FILETIME)] * 4

    def check(ok):
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())
        return ok

    # SET_QUOTA and TERMINATE are required for job assignment. No stop/kill limit is set.
    proc = check(kernel.OpenProcess(0x0100 | 0x0001 | 0x1000, False, pid))
    job = None
    try:
        if creation_time is not None:
            times = [w.FILETIME() for _ in range(4)]
            check(kernel.GetProcessTimes(proc, *(ctypes.byref(t) for t in times)))
            opened_time = times[0].dwHighDateTime << 32 | times[0].dwLowDateTime
            if opened_time != creation_time:
                raise RuntimeError("The selected evaluation process was replaced")
        name = (os.environ.get("MARTINI_SUNNY_CPU_JOB") if pid == os.getpid() else None)
        if not name:
            name = f"Local\\MartiniBlue.Sunny.CPU.{pid}"
        job = check(create(None, name))
        member = w.BOOL()
        check(kernel.IsProcessInJob(proc, job, ctypes.byref(member)))
        # Inherited children stay in the same job instead of stacking percentage limits.
        rate = (w.DWORD * 2)(0x1 | 0x4, 100)
        check(kernel.SetInformationJobObject(job, 15, ctypes.byref(rate), ctypes.sizeof(rate)))
        if not member:
            check(kernel.AssignProcessToJobObject(job, proc))
        actual = (w.DWORD * 2)()
        check(kernel.QueryInformationJobObject(job, 15, ctypes.byref(actual), ctypes.sizeof(actual), None))
        check(kernel.IsProcessInJob(proc, job, ctypes.byref(member)))
        if not member or tuple(actual) != tuple(rate):
            raise RuntimeError("Windows did not confirm the requested CPU cap")
        if pid == os.getpid():
            global _job_handle
            if _job_handle is None:
                _job_handle, job = job, None
            os.environ["MARTINI_SUNNY_CPU_JOB"] = name
        return actual[1] / 100
    finally:
        if job:
            kernel.CloseHandle(job)
        kernel.CloseHandle(proc)


def limit_cpu():
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    if os.name != "nt":
        allowed = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {max(allowed)})
        if os.getpriority(os.PRIO_PROCESS, 0) < 19:
            os.setpriority(os.PRIO_PROCESS, 0, 19)
        return
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    proc = ctypes.c_void_p(kernel.GetCurrentProcess())
    process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(proc, ctypes.byref(process_mask), ctypes.byref(system_mask)):
        raise ctypes.WinError()
    one = 1 << (process_mask.value.bit_length()-1)
    if not kernel.SetPriorityClass(proc, 0x40) or not kernel.SetProcessAffinityMask(proc, ctypes.c_size_t(one)):
        raise ctypes.WinError()
    cap_windows_worker(os.getpid())


def available_gib():
    if os.name != "nt":
        for line in open("/proc/meminfo", encoding="ascii"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024**2
        raise RuntimeError("Could not read available RAM")
    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("load",ctypes.c_uint32)] + [
            (k,ctypes.c_uint64) for k in ("total_phys","free_phys","total_page","free_page",
                                         "total_virtual","free_virtual","extra")]
    status = Status()
    status.size = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return status.free_phys / 1024**3


def desktop_idle_seconds():
    if os.name != "nt":
        return None
    class LastInput(ctypes.Structure):
        _fields_ = [("size",ctypes.c_uint32), ("tick",ctypes.c_uint32)]
    last = LastInput()
    last.size = ctypes.sizeof(last)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(last)):
        raise ctypes.WinError()
    return ((ctypes.windll.kernel32.GetTickCount()-last.tick) & 0xffffffff) / 1000


def wait_for_headroom(min_gib, min_idle=180):
    last_report = -float("inf")
    while True:
        free = available_gib()
        idle = desktop_idle_seconds() if min_idle else None
        if free >= min_gib and (idle is None or idle >= min_idle):
            return
        if time.monotonic()-last_report >= 300:
            reason = f"{free:.2f} GiB free (need {min_gib:g})"
            if idle is not None:
                reason += f", idle {idle:.0f}s (need {min_idle:g})"
            print(f"Waiting for laptop headroom: {reason}", flush=True)
            last_report = time.monotonic()
        time.sleep(30)
