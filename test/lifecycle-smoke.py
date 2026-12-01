"""Linux fixture integration; observations precede harness cleanup or PID namespace exit."""
import errno
import json
import os
from pathlib import Path
import select
import shutil
import signal
import socket
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'test/fixtures'
PORT = 38104
BUN = shutil.which('bun')
OMP = shutil.which('omp')


def await_state(check, seconds, description):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(.025)
    raise AssertionError('timeout: ' + description)


def exited(fd):
    return bool(select.select([fd], [], [], 0)[0])


def can_bind(port):
    with socket.socket() as s:
        try:
            s.bind(('127.0.0.1', port))
        except OSError as error:
            if error.errno == errno.EADDRINUSE:
                return False
            raise
        return True


def run_case(base, phase, action, sentinel):
    case = base / (phase + '-' + action)
    case.mkdir()
    home, tmp = case / 'home', case / 'tmp'
    agent = home / '.omp/agent'
    agent.mkdir(parents=True)
    tmp.mkdir()
    (agent / 'config.yml').write_text(json.dumps({'setupVersion': 3, 'models': {'offline': True},
        'retry': {'enabled': False, 'modelFallback': False}, 'compaction': {'enabled': False},
        'task': {'workerThreads': 0}, 'update': {'auto': False}}))
    (agent / 'agent-ondemand.yml').write_text(json.dumps({'presets': {'fixture': {
        'engine': str(FIXTURES / 'adapter.js'), 'model': 'fake', 'executable': BUN, 'port': PORT,
        'args': [str(case), 'lifecycle:' + phase], 'startupTimeoutMs': 15000, 'requestTimeoutMs': 15000}}}))
    env = {'HOME': str(home), 'TMPDIR': str(tmp), 'PI_CODING_AGENT_DIR': str(agent), 'PATH': os.environ['PATH'],
           'AGENT_ONDEMAND_DIAGNOSTICS': '1', 'AOD_TEST_DIR': str(case)}
    rpc = action == 'abort'
    cmd = [OMP, '--cwd', str(case), '--no-extensions', '--extension', str(ROOT), '--extension', str(FIXTURES / 'wait-tool.js'),
           '--no-session', '--no-prewalk', '--no-title', '--no-context-files', '--no-rules', '--no-skills', '--no-lsp',
           '--tools', 'fixture_wait', '--thinking', 'off', '--model', 'ondemand/fixture', '--mode', 'rpc' if rpc else 'json']
    if not rpc:
        cmd.extend(['-p', 'Exercise the fixture.'])
    out, err = case / 'out', case / 'err'
    handles = []
    with out.open('w') as stdout, err.open('w') as stderr:
        proc = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE if rpc else subprocess.DEVNULL,
                                stdout=stdout, stderr=stderr, cwd=case)
        def command(kind, **fields):
            proc.stdin.write((json.dumps({'type': kind, **fields}) + '\n').encode())
            proc.stdin.flush()
        def wait_for(f, label):
            def check():
                if f():
                    return True
                if proc.poll() is not None:
                    raise AssertionError(f'{label}: OMP exited {proc.returncode}: {stderr.name}: {err.read_text()[-1200:]}')
            await_state(check, 10, label)
        try:
            if rpc:
                command('prompt', message='Exercise the fixture.')
            identity = case / 'owned.json'
            wait_for(lambda: identity.is_file() and identity.stat().st_size, 'engine identity')
            info = json.loads(identity.read_text())
            assert info['owner'] != proc.pid
            handles.extend(os.pidfd_open(info[key]) for key in ('engine', 'descendant', 'owner'))
            sock = Path(info['socket'])
            assert sock.is_socket() and not can_bind(PORT)
            (case / 'go').touch()
            if phase in ('inference', 'tool'):
                wait_for(lambda: (case / phase).is_file(), phase)
            if action in ('TERM', 'KILL'):
                proc.send_signal(getattr(signal, 'SIG' + action))
            elif action == 'crash':
                signal.pidfd_send_signal(handles[0], signal.SIGKILL)
                if phase == 'tool':
                    # Crashing the engine must not kill an unrelated OMP tool.
                    await_state(lambda: all(map(exited, handles)) and not sock.parent.exists(), 5, 'engine cleanup during tool wait')
                    assert proc.poll() is None
                    (case / 'release-tool').touch()
            elif rpc:
                command('abort', id='cancel-fixture')
            if not rpc:
                proc.wait(timeout=15)
            else:
                def accepted():
                    lines = out.read_text().split('\n')[:-1]
                    return any(f.get('id') == 'cancel-fixture' and f.get('success') is True
                               for f in map(json.loads, lines))
                wait_for(accepted, 'RPC abort response')
            # No signals or directory removal by this observer until AFTER the evidence is recorded.
            deadline = time.monotonic() + 4
            def released():
                return (all(map(exited, handles)) and all(not Path(f'/proc/{info[k]}').exists() for k in ('engine', 'descendant'))
                        and not sock.parent.exists())
            while time.monotonic() < deadline and not released():
                time.sleep(.025)
            engine_gone, descendant_gone, owner_gone = map(exited, handles)
            evidence = [engine_gone, descendant_gone, can_bind(PORT), not sock.exists(), not sock.parent.exists(), released(), owner_gone]
            if owner_gone:
                # In a KILL case this observer is now the launcher's init. Only
                # reap it after the pidfd independently proved it had exited.
                try:
                    os.waitpid(info['owner'], os.WNOHANG)
                except ChildProcessError:
                    pass
            if rpc:
                # The live parent has not exited; removal can marginally precede its receipt of the exit status.
                await_state(lambda: '"event":"shutdown"' in err.read_text(), 2, 'live OMP cleanup receipt')
            records = [json.loads(l) for l in err.read_text().splitlines() if l.startswith('{"source":"agent-ondemand"')]
            shutdown = [r['outcome'] for r in records if r['event'] == 'shutdown']
            print(f'{phase:9} {action:6} engine-exited={evidence[0]} descendant-exited={evidence[1]} '
                  f'port-free={evidence[2]} socket-removed={evidence[3]} workspace-removed={evidence[4]} '
                  f'reaped={evidence[5]} owner-exited={evidence[6]} shutdown={shutdown}', flush=True)
            assert sentinel.poll() is None and not can_bind(PORT + 1), 'unrelated listener disturbed'
            if action == 'KILL':
                assert proc.returncode == -signal.SIGKILL
            if action == 'normal':
                assert proc.returncode == 0 and 'FIXTURE_COMPLETE' in out.read_text()
            if action == 'crash':
                assert '"stopReason":"error"' in out.read_text(), 'engine crash was not returned as a failed inference'
            return all(evidence) and (not shutdown if action == 'KILL' else shutdown == ['force-killed'])
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if proc.stdin:
                proc.stdin.close()
            for fd in handles:
                if not exited(fd):
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                    select.select([fd], [], [], 2)
                os.close(fd)


if __name__ == '__main__':
    assert os.getpid() == 1 and [name for _, name in socket.if_nameindex()] == ['lo'], 'use the isolated lifecycle test command'
    assert OMP and BUN
    cases = [('complete', 'normal'), ('escaped', 'KILL')]
    cases += [(p, s) for s in ('TERM', 'KILL', 'crash', 'abort') for p in ('startup', 'inference', 'tool')]
    with tempfile.TemporaryDirectory(prefix='aod-life-') as root:
        version = subprocess.check_output([OMP, '--version'], text=True, env={'HOME': root, 'PATH': os.environ['PATH']}).strip()
        if expected := os.environ.get('AGENT_ONDEMAND_TEST_OMP_VERSION'):
            assert version == 'omp/' + expected, (OMP, version, expected)
        print(f'Testing {version} at {OMP}', flush=True)
        sentinel = subprocess.Popen([BUN, str(FIXTURES / 'lifecycle-engine.js'), '--listener', str(PORT + 1)], stdout=subprocess.PIPE)
        try:
            assert sentinel.stdout.readline().strip() == b'listening'
            failed = []
            for phase, action in cases:
                if not run_case(Path(root), phase, action, sentinel):
                    failed.append((phase, action))
            assert not failed, f'incomplete cleanup: {failed}'
        finally:
            sentinel.kill()
            sentinel.wait()
