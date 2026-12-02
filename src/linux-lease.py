"""One foreground engine invocation. EOF on stdin releases its lease, even on host SIGKILL."""
import ctypes
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time

# Private exit protocol with launcher.js. Only return these codes AFTER cleanup.
NOT_STARTED, STOPPED, KILLED, EXITED = range(20, 24)
CHILDREN = '/proc/thread-self/children'


def reap_tree(engine, ended, timeout):
    # The engine is a session leader and has not been reaped: its PGID cannot have been reused.
    try:
        os.killpg(engine.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    started = time.monotonic()
    grace, deadline = started + 0.8, started + timeout
    forced = False
    escalated = set()
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:  # The subreaper has no children, including adopted descendants.
            return KILLED if forced else EXITED if ended else STOPPED
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError('owned engine tree did not exit after SIGKILL')
        if pid:
            if pid in escalated:
                forced |= os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL
                escalated.remove(pid)
            if pid == engine.pid:
                engine.returncode = os.waitstatus_to_exitcode(status)
            continue
        if now >= grace:
            # Only this single-threaded process reaps these children. Their PIDs
            # stay pinned until our next waitpid. Orphans that used setsid() also
            # become direct children; no global process scan or PID file is used.
            with open(CHILDREN) as children:
                for pid in map(int, children.read().split()):
                    if pid not in escalated:
                        os.kill(pid, signal.SIGKILL)
                        escalated.add(pid)
        time.sleep(.01)


def serve(workspace, timeout):
    # stdout is a one-shot handshake. Engine output uses stderr; its stdin is
    # /dev/null. No descendant can inherit the host's write end of the lease.
    os.write(1, os.fsencode(workspace))
    os.close(1)
    command = sys.stdin.buffer.readline()
    watch = select.poll()
    watch.register(0, select.POLLIN)
    if not command or watch.poll(0):
        return NOT_STARTED
    argv, additions = json.loads(command)
    try:
        engine = subprocess.Popen(argv, cwd=workspace, env=os.environ | additions, stdin=subprocess.DEVNULL,
                                  stdout=2, stderr=2, start_new_session=True)
    except OSError as exc:
        print(f'Could not launch local engine: {exc}', file=sys.stderr)
        return NOT_STARTED
    ended = False
    try:
        fd = os.pidfd_open(engine.pid)
        try:
            watch.register(fd, select.POLLIN)
            ended = any(ready == fd for ready, _ in watch.poll())
        finally:
            os.close(fd)
    finally:
        outcome = reap_tree(engine, ended, timeout)
    if ended:
        # Do not let EPIPE on a dead OMP's log pipe interrupt tree cleanup.
        print(f'Local engine exited ({engine.returncode}).', file=sys.stderr)
    return outcome


def main():
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), 'cannot become engine child subreaper')
    os.close(os.pidfd_open(os.getpid()))  # Check kernel support before starting anything.
    with open(CHILDREN):
        pass
    workspace = tempfile.mkdtemp(prefix='agent-ondemand-', dir=sys.argv[1])
    try:
        return serve(workspace, int(sys.argv[2]) / 1000)
    finally:
        shutil.rmtree(workspace)


if __name__ == '__main__':
    sys.exit(main())
