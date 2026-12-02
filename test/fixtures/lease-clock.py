"""Exercise the real lease loop on a deterministic clock; GPU integration tests observe real exits."""
import io
import json
import runpy
import signal
import sys
from types import SimpleNamespace

reap = runpy.run_path(sys.argv[1])['reap_tree']


def trial(budget, exits_at):
    now, signals, reaped = 0., {}, False
    child = SimpleNamespace(pid=42)

    def send(pid, sig):
        assert pid == child.pid and sig not in signals
        signals[sig] = now

    def waitpid(pid, flags):
        nonlocal reaped
        assert pid == -1 and flags == 1
        if reaped:
            raise ChildProcessError
        if now < exits_at:
            return 0, 0
        reaped = True
        return child.pid, signal.SIGKILL

    def sleep(seconds):
        nonlocal now
        now += seconds

    reap.__globals__.update(os=SimpleNamespace(killpg=send, kill=send, waitpid=waitpid, WNOHANG=1,
                                             WIFSIGNALED=lambda s: s == signal.SIGKILL, WTERMSIG=lambda s: s,
                                             waitstatus_to_exitcode=lambda s: -s),
                            time=SimpleNamespace(monotonic=lambda: now, sleep=sleep),
                            open=lambda path: io.StringIO(str(child.pid)))
    try:
        assert reap(child, False, budget) == reap.__globals__['KILLED'] and reaped
        outcome = 'reaped after SIGKILL'
    except TimeoutError:
        outcome = 'timeout'
    return dict(outcome=outcome, elapsed=now, term=signals[signal.SIGTERM], kill=signals[signal.SIGKILL])


print(json.dumps([trial(2.8, 7.5), trial(10, 7.5), trial(10, 10.5)]))
