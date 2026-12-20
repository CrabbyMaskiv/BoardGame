"""Synchronous JSON-lines client for one isolated C# match process per episode."""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import queue
import secrets
import subprocess
import threading


class KernelError(RuntimeError):
    def __init__(self, message, *, code='transport_error', fatal=True):
        super().__init__(message)
        self.code = code
        self.fatal = fatal


class GameEnvironment:
    """Single-caller environment. Build Kernel once before constructing environments."""
    def __init__(self, kernel_dir=None, *, command=None, timeout=30, setup_policy=None):
        self.setup_policy = setup_policy
        self.kernel_dir = Path(kernel_dir or Path(__file__).resolve().parent.parent / 'Kernel').resolve()
        dll = self.kernel_dir / 'bin' / 'Debug' / 'net8.0-windows' / 'BoardGame.dll'
        self.command = list(command) if command is not None else ['dotnet', str(dll), 'train']
        if timeout <= 0:
            raise ValueError('timeout must be positive')
        self.timeout = timeout
        self._process = None
        self._threads = []
        self._responses = queue.Queue()
        self._logs = deque(maxlen=100)
        self._request_id = 0
        self._ended = True
        self._sampling = False

    @property
    def recent_logs(self):
        return ''.join(self._logs)

    @staticmethod
    def _seed(seed):
        if seed is None:
            seed = secrets.randbelow(2**31)
        if type(seed) is not int or not -(2**31) <= seed < 2**31:
            raise ValueError('seed must be a signed 32-bit integer')
        return seed

    def _start(self):
        self.close()
        self._responses = queue.Queue()
        self._logs = deque(maxlen=100)
        self._request_id = 0
        self._process = subprocess.Popen(
            self.command, cwd=self.kernel_dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding='utf-8', bufsize=1,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        process, responses, logs = self._process, self._responses, self._logs

        def read_responses():
            try:
                for line in process.stdout:
                    responses.put(line)
            finally:
                responses.put(None)

        def read_logs():
            for line in process.stderr:
                logs.append(line)

        self._threads = [threading.Thread(target=read_responses, daemon=True),
                         threading.Thread(target=read_logs, daemon=True)]
        for thread in self._threads:
            thread.start()

    def _setup_config(self, config):
        if self.setup_policy is not None:
            return dict(config or {}, learned_setup=True)
        if config and config.get('learned_setup'):
            raise ValueError('learned_setup requires a Python setup_policy')
        return config or {}

    def sample_setup(self, *, seed, config):
        """Reuse one process for independent opening observations only. No gameplay steps."""
        if not self._ended:
            raise RuntimeError('Cannot sample during a live game')
        if self._process is None or not self._sampling:
            self._start()
            self._sampling = True
        return self._request('sample_setup', seed=self._seed(seed), config=self._setup_config(config))['observation']

    def reset(self, *, seed=None, config=None):
        seed = self._seed(seed)
        self._start()
        try:
            result = self._request('initialize', seed=seed, config=self._setup_config(config))
        except Exception:
            self.close()
            raise
        self._ended = False
        return result['observation'], result['info']

    def step(self, action):
        if self._ended:
            raise RuntimeError('Call reset() before stepping a new episode')
        result = self._request('step', action=action)
        self._ended = result['terminated'] or result['truncated']
        return (result['observation'], result['rewards'], result['terminated'],
                result['truncated'], result['info'])

    def _request(self, command, **payload):
        if self._process is None:
            raise RuntimeError('Environment is closed')
        self._request_id += 1
        # Serialize before sending so local serialization failures cannot partially execute a step.
        line = json.dumps({'request_id': self._request_id, 'command': command, **payload}, allow_nan=False)
        try:
            self._process.stdin.write(line + '\n')
            self._process.stdin.flush()
            while True:
                raw = self._responses.get(timeout=self.timeout)
                if raw is None:
                    raise KernelError('Kernel exited without a response. ' + self.recent_logs)
                response = json.loads(raw)
                if response.get('protocol_version') != 1 or response.get('request_id') != self._request_id:
                    raise KernelError('Unexpected protocol version or response ID')
                if 'setup' not in response:
                    break
                try:
                    formation = self.setup_policy(response['setup'])
                    reply = json.dumps(dict(request_id=self._request_id, formation=formation), allow_nan=False)
                    self._process.stdin.write(reply + '\n')
                    self._process.stdin.flush()
                except BaseException:
                    self.close()
                    raise
            if not response['ok']:
                error = response['error']
                raise KernelError(error['message'], code=error['code'], fatal=error['fatal'])
            return response['result']
        except KernelError as error:
            if error.fatal:
                self.close()
            raise
        except (OSError, ValueError, KeyError, TypeError, queue.Empty) as error:
            self.close()  # Never retry a timed-out action: it may already have executed.
            raise KernelError(f'Kernel communication failed: {type(error).__name__}: {error}') from error

    def close(self):
        process, self._process = self._process, None
        self._sampling = False
        self._ended = True
        if process is None:
            return
        try:
            process.stdin.close()  # EOF asks the host to exit.
        except OSError:
            pass
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        for thread in self._threads:
            thread.join(timeout=2)
        for stream in (process.stdout, process.stderr):
            stream.close()
        self._threads = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
