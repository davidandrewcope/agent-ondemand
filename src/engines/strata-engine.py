"""Lease-owned bootstrap for the qualified Swift native CUDA/CPU bundle."""
import contextlib
import hashlib
import importlib
import json
import os
import re
import stat
import subprocess
import sys
import threading
from pathlib import Path

_STRATA_SOURCE = "6e38f588a646c0ee6948a74afbe670eb75896106"
_STRATA_VERSION = "0.1.64"
_STRATA_ENGINE_SHA = "ce8b7e2dde79f27ab5cca73db849da63fc601016eebe49afeb6ef8aec73b2504"
_STRATA_ENGINE_FILES = {
    "strata": (71101672, _STRATA_ENGINE_SHA),
    # Local CUDA sm_86 manifest shipped alongside this executable.
    "BUILD.json": (204, "4237b2de5a11c76eb1a9d9e1a97c835cad6afc145ce5ad9bd3e25be2bd33023c"),
}
_STRATA_CONTEXT = 131072
_STRATA_EXPERTS = 24576
_STRATA_ARENA_BYTES = 50292326400
_STRATA_SHARDS = tuple(f"Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-{n:05d}-of-00002.gguf" for n in (1, 2))
_STRATA_ARGS = {
    "--pack": None, "--expert-profile": None, "--mtp": None, "--expert-cache": "auto", "--prefill": "auto",
    "--spec": "4", "--max-context": str(_STRATA_CONTEXT), "--kv": "int8", "--kv-resident": "32768",
    "--spec-min-p": "0.5", "--adapt-every": "1", "--adapt-swaps": "160", "--adapt-decay": "0.97",
    "--pcie-frac": "0.36",
}

# Whole-file SHA-256 up to 100 MiB, including the executable, metadata, and layouts. For larger payloads
# pin the inode and length and check 17 evenly spaced 64 KiB ranges, including both ends.
_STRATA_MODELS = dict(zip(_STRATA_SHARDS, (
    (44900816736, "e0863894edc04679fadf8d92caac7f58da4b07bd85a0fe3f0dc6216f9b92f0d4"),
    (38842920384, "9e75b1d4c31f01225056c3f901c7064e0c3130e1582cfffc8f67f84d1758ec87"),
), strict=True))
_STRATA_PACK = {
    "dense.bin": (1538035200, "8032c9cb3c73190ef8454db5762c022e447f0550ec92878d8d26bf3d9885e3f7"),
    "index.txt": (93691, "d83b66e10838fbe6fbfe5be3d027403644382e79b05680001134a661a2ecd092"),
    "native_experts.txt": (5370, "540776d2ccbfa5006631e8813341ceb1d7f19b8c96a5d6dacd39bac871bdcb69"),
    "conversions.json": (35627, "13a6e8387ae050d148db1277d20b51402ec916b88d8547eb83f9d35cc1a9c5d6"),
    "tokenizer": {
        "chat_template.jinja": (8952, "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"),
        "merges.txt": (3353258, "4ba698529766c7a2f5052083ea10cdf2485577f5237a332ee291054eb11e3332"),
        "token_type.json": (744960, "5088c8c298fc06af8382ddb3b76c888703ac2634e82263b97eedcc2ad202738b"),
        "tokenizer.json": (541, "c0bd435efbc6c3b28964b47999afe16c4ad268c7c7c4e8cb3af410796a6f30bf"),
        "vocab.json": (5737005, "4ba64f0332abcfb0b600b7df1537d1e836e68009d5fb7cdb77339738dc6365c4"),
    },
}
_STRATA_MTP = {
    "dense.bin": (116099072, "c042c571c258746438cd7a5f1ffb84baf7116a468a72fb18984eecf6a67754c9"),
    "experts.bin": (707788800, "a14fce1ce566bf73b0f239e74fc35b11da7625b29623a8a52d70402d7575cc59"),
    "dense.txt": (1851, "991456cf4eb266eb8a888c349e548d11bc640f5dbd9149439aa9786af0f732fd"),
    "draft_vocab.bin": (425196, "b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91"),
}
_STRATA_PROFILE = (196632, "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf")


def _strata_verify_source(root):
    checkout = root.parent
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_NO_REPLACE_OBJECTS="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CONFIG_NOSYSTEM="1")

    def git(*args):
        return subprocess.check_output(
            ["/usr/bin/git", "-c", "core.fsmonitor=false", "-C", checkout, *args],
            env=env, text=True, stdin=subprocess.DEVNULL, timeout=10,
        )

    if (git("rev-parse", "--show-toplevel", "--verify", "HEAD").splitlines() != [str(checkout), _STRATA_SOURCE]
            or git("rev-parse", "--verify", "refs/tags/v0.2.18^{commit}").strip() != _STRATA_SOURCE
            or any(not row.startswith("H ") for row in git("ls-files", "-v").splitlines())
            or git("status", "--porcelain=v1", "--untracked-files=no", "--ignore-submodules=none")):
        raise ValueError(f"Strata requires a clean tracked Terminal v0.2.18 checkout at {_STRATA_SOURCE}")


def _strata_canonical(path):
    path = Path(path)
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise ValueError(f"Strata requires a canonical absolute path: {path}")
    return path


def _strata_options(args):
    paths, seen = {}, set()
    args = iter(args)
    for flag in args:
        if flag in seen or (flag not in _STRATA_ARGS and flag != "--prompt-cache-spread"):
            raise ValueError(f"Unsupported or duplicate Strata argument: {flag}")
        seen.add(flag)
        if flag == "--prompt-cache-spread":
            continue
        value = next(args, None)
        if value is None:
            raise ValueError(f"Missing value for Strata argument: {flag}")
        expected = _STRATA_ARGS[flag]
        if expected is None:
            paths[flag] = _strata_canonical(value)
        elif value != expected:
            raise ValueError(f"Strata requires {flag} {expected}")
    if seen != _STRATA_ARGS.keys() | {"--prompt-cache-spread"}:
        raise ValueError("Strata requires all qualified Swift native arguments")
    return paths


def _strata_environment(workspace):
    # A numeric mask depends on CUDA's ordering. Use the stock PCI order by default;
    # keep an explicit ordering so an ordinal cannot silently select a different card.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    if not re.fullmatch(r"0|[1-9][0-9]*|GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", visible):
        raise ValueError("Strata needs exactly one visible CUDA device (ordinal or GPU UUID)")
    order = os.environ.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if order not in ("PCI_BUS_ID", "FASTEST_FIRST"):
        raise ValueError("Unsupported CUDA_DEVICE_ORDER for the selected Strata GPU")
    for name in ("home", "cache", "config", "data", "tmp"):
        (workspace / name).mkdir(mode=0o700)
    return {
        "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": str(workspace / "home"),
        "XDG_CACHE_HOME": str(workspace / "cache"), "XDG_CONFIG_HOME": str(workspace / "config"),
        "XDG_DATA_HOME": str(workspace / "data"), "XDG_STATE_HOME": str(workspace / "data"),
        "TMPDIR": str(workspace / "tmp"), "CUDA_CACHE_PATH": str(workspace / "cache"),
        "CUDA_VISIBLE_DEVICES": visible, "CUDA_DEVICE_ORDER": order, "CUDA_MODULE_LOADING": "EAGER",
        "STRATA_KEEP_LEFTOVERS": "1", "STRATA_START_RETRIES": "0", "STRATA_ENGINE_NICE": "0",
        "STRATA_OOMD_ROOM": "0", "STRATA_OOMD_PACER": "0", "STRATA_OOMD_TRIM": "0", "STRATA_ROUTE_TAIL_SKIP": "0",
        "STRATA_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "GGML_NO_BACKTRACE": "1", "MALLOC_ARENA_MAX": "2",
    }


def _strata_signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class _StrataInputs:
    def __init__(self, stack, base):
        self.stack = stack
        self.base = base
        self.pinned = {}
        base.mkdir(mode=0o700)

    def pin(self, source, dest, expected, parent_fd):
        fd = os.open(source.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
        self.stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Not a regular Strata input: {source}")
        size, fingerprint = expected
        if info.st_size != size:
            raise ValueError(f"Strata input has the wrong size: {source}")
        if size > (100 << 20):
            digest = hashlib.sha256()
            span = 64 << 10
            for i in range(17):
                chunk = os.pread(fd, span, (size - span) * i // 16)
                if len(chunk) != span:
                    raise ValueError(f"Short read for Strata fingerprint: {source}")
                digest.update(chunk)
            actual = digest.hexdigest()
        else:
            os.set_blocking(fd, True)
            with open(fd, "rb", closefd=False) as file:
                actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != fingerprint:
            raise ValueError(f"Strata input does not match the qualified bundle: {source}")
        self.pinned[source] = (fd, info)
        dest.symlink_to(f"/proc/{os.getpid()}/fd/{fd}")

    def tree(self, source, dest, layout, *, exact=True, parent_fd=None):
        # Walk source directories by descriptor; only the reviewed manifest is visible to the loader.
        # A pack with experts.bin, a second index, or other extras cannot change the native input selection.
        dest.mkdir(mode=0o700)
        dir_fd = os.open(source if parent_fd is None else source.name,
                         os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        try:
            if exact and set(os.listdir(dir_fd)) != layout.keys():
                raise ValueError(f"Unexpected or missing Strata inputs in {source}")
            for name, spec in layout.items():
                if isinstance(spec, dict):
                    self.tree(source / name, dest / name, spec, parent_fd=dir_fd)
                else:
                    self.pin(source / name, dest / name, spec, dir_fd)
        finally:
            os.close(dir_fd)
        return dest

    def unchanged(self):
        for path, (fd, original) in self.pinned.items():
            identity = _strata_signature(original)
            if (identity != _strata_signature(os.fstat(fd))
                    or identity != _strata_signature(path.stat(follow_symlinks=False))):
                raise ValueError(f"Strata input changed during startup: {path}")

    def info(self, source):
        return self.pinned[source][1]


def _strata_tokenizer(path):
    from strata_tokenizer import Tokenizer

    vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for token, index in vocab.items():
        tokens[index] = token
    config = json.loads((path / "tokenizer.json").read_text(encoding="utf-8"))
    return Tokenizer(tokens, (path / "merges.txt").read_text(encoding="utf-8").split("\n"),
                     json.loads((path / "token_type.json").read_text(encoding="utf-8")),
                     config["pre"], config["special_ids"])


def _strata_device(proc_root):
    # The NVIDIA driver's PCI-to-device-minor mapping plus the child's actual open character-device
    # descriptors. Never infer device ownership from a CUDA ordinal, nvidia-smi totals or a process name.
    devices = {}
    for gpu in Path("/proc/driver/nvidia/gpus").iterdir():
        if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", gpu.name):
            continue
        entries = (gpu / "information").read_text(encoding="utf-8")
        minor = re.search(r"^Device Minor:\s+(\d+)$", entries, re.MULTILINE)
        if minor:
            try:
                info = Path(f"/dev/nvidia{minor[1]}").stat()
            except FileNotFoundError:  # only the selected device may be exposed in a container
                continue
            if stat.S_ISCHR(info.st_mode):
                devices[info.st_rdev] = gpu.name
    opened = set()
    for descriptor in (proc_root / "fd").iterdir():
        try:
            info = descriptor.stat()
        except FileNotFoundError:  # a transient fd may close during the walk
            continue
        if stat.S_ISCHR(info.st_mode) and info.st_rdev in devices:
            opened.add(devices[info.st_rdev])
    if len(opened) != 1:
        raise ValueError(f"Strata native PID {proc_root.name} did not open exactly one identifiable NVIDIA GPU")
    return opened.pop()


def _strata_verify_loaded(engine, log, stage, model, exe_info, model_info):
    info = engine.info
    slots = info.get("expert_slots", 0)
    workers = info.get("pool_workers", 0)
    effective = {
        "engine": _STRATA_VERSION, "context": _STRATA_CONTEXT, "kv": "int8", "kv_resident": 32768,
        "experts": _STRATA_EXPERTS, "expert_slots_primary": slots, "prefill_stages": 1,
        "pcie_frac": "0.36", "spec_min_p": "0.50", "mtp_max": 4, "arena_mib": _STRATA_ARENA_BYTES >> 20,
    }
    if (engine.max_context != _STRATA_CONTEXT or engine.batch != 0 or not engine.can_stop
            or not 0 < slots < _STRATA_EXPERTS or workers <= 0 or info.get("prefill_cap", 0) <= 0
            or any(info.get(key) != value for key, value in effective.items())):
        raise ValueError(f"Strata native effective settings do not match the qualified hybrid profile: {info}")

    # The native arena has no experts.bin (strict staged pack), no mmap or shared arena flag, and no inherited
    # arena switches. This build checks every role against the actual GGUF tensor in its named shard, including
    # the Swift layer 14 split, then load_experts_gguf must finish all _STRATA_ARENA_BYTES before READY. The full
    # hash of native_experts.txt qualifies that specific cross-shard layout; positive arena-load evidence is
    # required even though the second inode can legitimately be unmapped after the copy.
    loaded = log.read_text(encoding="utf-8", errors="replace")
    expected_logs = {
        "dense pack": f"of weights loaded from {stage['--pack']} in ",
        "ranking profile": f"strata generate: profile {stage['--expert-profile']}: {_STRATA_EXPERTS} ranked pairs,",
        "PLE table": f"strata generate: PLE on, table 320001536 rows of {model}\n",
        "cross-shard arena": f"strata generate: loaded {_STRATA_ARENA_BYTES / (1 << 30):.2f} GiB at ",
        "arena read": "strata generate: expert arena read ",
        "CPU kernels": "strata generate: CPU expert kernels: ",
        "MTP layer": "strata mtp: draft layer loaded, ",
        "MTP vocabulary": "strata mtp: draft head over 106299 tokens ",
    }
    missing = [name for name, mark in expected_logs.items() if mark not in loaded]
    if not re.search(r"^strata generate: GPU 0: [^\n]+, compute capability 8\.6$", loaded, re.MULTILINE):
        missing.append("sm_86 CUDA device")
    if missing:
        raise ValueError(f"Strata native startup did not attest: {', '.join(missing)}")

    proc_root = Path(f"/proc/{engine.proc.pid}")
    actual = (proc_root / "exe").stat()
    if (actual.st_dev, actual.st_ino) != (exe_info.st_dev, exe_info.st_ino):
        raise ValueError("Strata native PID did not execute the verified engine inode")
    major, minor = os.major(model_info.st_dev), os.minor(model_info.st_dev)
    with (proc_root / "maps").open(encoding="utf-8", errors="replace") as maps:
        for line in maps:
            _, permissions, _, dev, inode, *_ = line.split(maxsplit=5)
            if (permissions.startswith("r") and int(inode) == model_info.st_ino
                    and tuple(int(part, 16) for part in dev.split(":")) == (major, minor)):
                break
        else:
            raise ValueError("Strata native PID did not map the verified first GGUF inode")
    return _strata_device(proc_root), slots, workers


@contextlib.contextmanager
def open_strata_engine(root, model_path, args, workspace):
    root = _strata_canonical(root)
    model_path = _strata_canonical(model_path)
    if root.name != "terminal" or model_path.name != _STRATA_SHARDS[0]:
        raise ValueError("Strata requires its Terminal checkout and the first Swift IQ3_S GGUF shard")
    shards = [model_path, _strata_canonical(model_path.with_name(_STRATA_SHARDS[1]))]
    paths = _strata_options(args)
    env = _strata_environment(workspace)
    # This is a dedicated isolated Python bridge. Upstream evaluates its own environment both at import
    # time and during requests; a clean Popen env alone would not constrain the Python service.
    os.environ.clear()
    os.environ.update(env)
    _strata_verify_source(root)

    with contextlib.ExitStack() as stack:
        base = workspace / "strata-inputs"
        inputs = _StrataInputs(stack, base)
        binary = root / "engine" / "strata"
        exe_dir = inputs.tree(binary.parent, base / "engine", _STRATA_ENGINE_FILES, exact=False)
        native_model = inputs.tree(model_path.parent, base / "model", _STRATA_MODELS, exact=False) / model_path.name
        pack = inputs.tree(paths["--pack"], base / "pack", _STRATA_PACK)
        mtp = inputs.tree(paths["--mtp"], base / "mtp", _STRATA_MTP)
        profile_path = paths["--expert-profile"]
        profile = inputs.tree(profile_path.parent, base / "profile",
                              {profile_path.name: _STRATA_PROFILE}, exact=False) / profile_path.name
        manifest = json.loads((pack / "conversions.json").read_text(encoding="utf-8"))
        if manifest["source_shards"] != [{"name": s.name, "size": inputs.info(s).st_size} for s in shards]:
            raise ValueError("Strata pack conversion manifest does not match both pinned GGUF shards")
        inputs.unchanged()

        sys.path.insert(0, str(root))
        server = importlib.import_module("serve.server")
        tokenizer = _strata_tokenizer(pack / "tokenizer")
        template = server.ChatTemplate(pack / "tokenizer" / "chat_template.jinja")

        # Upstream's Popen wraps a lifeline helper and installation-wide PID tracking. Our lease owns
        # the child group and is the subreaper, so directly launch the one already verified binary.
        def native_popen(_what, command, **kwargs):
            return subprocess.Popen(command, **kwargs)

        server.popen = native_popen

        class LeaseEngine(server.StrataEngine):
            def restart(self, *args, **kwargs):
                raise self.unavailable()

            def unavailable(self):
                code = self.exit_code()
                detail = self.last_err or self.silent_note
                return server.EngineDied(f"Strata native engine is unavailable (exit code {code})"
                                         + (f": {detail}" if detail else ""))

            def exit_code(self):
                return self.proc.poll()

            def end_for_restart(self):
                self.ended = True
                self.proc.kill()

            def _silent(self, what):
                self.silent_note = what
                self.end_for_restart()
                return server.EngineSilent(f"{what}; the server ended the engine")

        class LeaseService(server.Service):
            def ensure_loaded(self):
                if not self.loaded():
                    raise self.engine.unavailable()

            def _say_died(self, error):
                print(f"[strata] {error}", file=sys.stderr, flush=True)

        stage = {"--pack": pack, "--mtp": mtp, "--expert-profile": profile}
        # Only replace a known path flag's next literal value. Keep all operator option spelling and order.
        native_args = [str(stage.get(args[i - 1], arg)) if i else arg for i, arg in enumerate(args)]
        native_args.extend(("--native", str(native_model), "--ple-gguf", str(native_model), "--conversation-spill-mib", "0"))
        log = workspace / "strata-native.log"
        engine = LeaseEngine(str(exe_dir / "strata"), native_args, cwd=str(workspace), log=str(log), env=env)
        svc = LeaseService(engine, tokenizer, template, model_name=model_path.name, fit_max_tokens=False)
        svc.offline = True
        svc.model_arch = "qwen4exp"  # stock Flash-Next model card defaults; the request can still choose sampling
        svc.ensure_loaded()

        device, slots, workers = _strata_verify_loaded(engine, log, stage, native_model,
                                                      inputs.info(binary), inputs.info(model_path))
        ids, _, limit = svc.prepare([{"role": "user", "content": "Write the numbers from one to twenty, separated by commas."}],
                                    None, {"enable_thinking": False}, max_new=8)
        # Decode's DONE reports completed work on the owned pipe. Its cache hits are dispatched CUDA routes,
        # not weights resident in VRAM. The native verifier counts non-offloaded misses as CPU work.
        tokens = sum(t is not None for t in engine.generate(ids, limit, {"temperature": 0}, threading.Event()))
        done = engine.last
        hits, lookups, offloaded = (done.get(key, -1) for key in ("hits", "lookups", "offloaded"))
        if (not 2 <= tokens <= limit or done.get("generated") != tokens or done.get("prompt_tokens") != len(ids)
                or done.get("finish") not in ("length", "stop") or not 0 < hits < lookups or offloaded < 0):
            raise ValueError(f"Strata native warmup did not complete a hybrid decode: {done}")
        svc.ensure_loaded()
        inputs.unchanged()
        receipt = {
            "protocol": 1, "source": _STRATA_SOURCE, "engine_version": _STRATA_VERSION, "engine_sha256": _STRATA_ENGINE_SHA,
            "placement": "hybrid", "model_path": str(model_path), "shards": [str(path) for path in shards],
            "pack_path": str(paths["--pack"]), "profile_path": str(profile_path), "mtp_path": str(paths["--mtp"]),
            "tokenizer_path": str(paths["--pack"] / "tokenizer"), "model_id": svc.model, "engine_pid": engine.proc.pid,
            "context": engine.max_context, "slots": 1, "device": device, "expert_slots": slots, "experts": _STRATA_EXPERTS,
            "pool_workers": workers, "warmup_tokens": tokens, "warmup_hits": hits, "warmup_lookups": lookups,
            "warmup_offloaded": offloaded,
        }
        # No upstream close(), restart or waiting for a driver teardown. On bridge exit the lease's
        # group/subreaper cleans up the native process and then removes the whole workspace.
        yield svc, receipt, server
