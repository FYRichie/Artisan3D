"""Landlock filesystem sandbox: a READ allow-list over the whole Claude session, and a write
sandbox for code the agents wrote.

READS. The launcher (`claude_run.sh`) starts Claude Code as

    python artisan3d/tools/shared/sandbox.py --reads -- claude ...

so the session and everything it ever starts — the Read tool, every Bash call, every fork, every
hook and the check scripts the hooks run — may READ only what `readable_roots` lists: the run's
own dir, the repo, the Python envs, the model and JIT caches,
Claude Code's own files and the system dirs. Anything not listed (every dataset, the held-out
store, other runs, the rest of the disk and $HOME) cannot be opened, whatever path a command
builds. A Landlock ruleset is inherited across fork and exec and can only be tightened, so no
process of the session can lift it. The frames are prepared before this (`prepare_run.py`, which
reads the dataset) and the held-out views scored after it.
`--reads` fails CLOSED: if the ruleset cannot be applied, Claude is not started.

WRITES. Below: the write sandbox, applied per child on top of the read list.

Restricts a child process (and everything it exec/forks) so it can WRITE only under OUTPUT_DIR
plus a small set of temp/GPU/cache dirs — everything else on disk, crucially the repo tree, is
read-only. This layer leaves reads and execs alone (the read list above bounds them), so imports,
model checkpoints and the GPUs all still work.

Why Landlock and not Claude Code's Bash sandbox (bubblewrap): that one mounts a fresh `/dev`, so
`/dev/nvidia*` is gone inside it, and it wraps a whole Bash call, never one child of a tool. And a
host with `apparmor_restrict_unprivileged_userns` blocks bwrap's user namespace. Landlock (LSM,
kernel ≥5.13) lets an ordinary process irreversibly drop its own write access — no root, setuid or
namespaces — and leaves `/dev` alone. A restricted process can only ever tighten its access.

Every piece of agent-written code runs behind it:
  * a fork, run with Bash:
        python artisan3d/tools/shared/sandbox.py -- python <fork>.py --json '<args>'
  * the headless Blender every `execute_blender_code` call runs in
    (`artisan3d/blender_headless/start.py`).
In code:

    from artisan3d.tools.shared import sandbox
    cmd, env = sandbox.wrap([sys.executable, script, ...], env)   # cmd = [python, sandbox.py, --, ...]
    subprocess.run(cmd, env=env, ...)                             # shell=False

The shim applies the ruleset in the fresh child, then execs the real command. If sandboxing is
disabled (`ARTISAN3D_SANDBOX=0`) or Landlock is unavailable, `wrap` returns the command unchanged
so a run never fails merely because the sandbox isn't supported. `ARTISAN3D_SANDBOX=strict` makes
the shim refuse to run the command if the ruleset cannot be applied (fail-closed). Extra writable
dirs can be added with `ARTISAN3D_SANDBOX_WRITABLE=/path1:/path2`. The guard refuses any agent
command that names one of these variables.
"""

from __future__ import annotations

import ctypes
import os
import struct
import sys

# ── Landlock syscall numbers (x86_64) + the write-ish access rights we control ──────────────
_NR_create_ruleset = 444
_NR_add_rule = 445
_NR_restrict_self = 446
_PR_SET_NO_NEW_PRIVS = 38
_RULE_PATH_BENEATH = 1

# Handle every access that CREATES or MODIFIES on-disk state; leave READ_FILE/READ_DIR/EXECUTE and
# IOCTL_DEV/REFER unhandled so reads, execs, and device ioctls (CUDA) stay unrestricted.
_WRITE_ACCESS = (
    (1 << 1)   # WRITE_FILE
    | (1 << 4)  # REMOVE_DIR
    | (1 << 5)  # REMOVE_FILE
    | (1 << 6)  # MAKE_CHAR
    | (1 << 7)  # MAKE_DIR
    | (1 << 8)  # MAKE_REG
    | (1 << 9)  # MAKE_SOCK
    | (1 << 10)  # MAKE_FIFO
    | (1 << 11)  # MAKE_BLOCK
    | (1 << 12)  # MAKE_SYM
    | (1 << 14)  # TRUNCATE (ABI 3+; ignored by older kernels via the size arg)
)

_abi_version: int | None = None

# REFER (ABI 2+): moving a file into a DIFFERENT directory. It is the one right every Landlock
# ruleset denies even when it does not handle it, so a ruleset that leaves it out turns every
# such rename into EXDEV — the write-a-temp-then-os.replace pattern of triton's cache, the HF hub
# and atomic JSON writes (Trellis2's triton compile fails this way). Both rulesets
# grant it; Landlock still refuses a move that would give the file rights it lacked where it was.
_REFER = 1 << 13


def _abi() -> int:
    """The kernel's Landlock ABI version, 0 when unsupported (cached)."""
    global _abi_version
    if _abi_version is None:
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            v = libc.syscall(ctypes.c_long(_NR_create_ruleset), None,
                             ctypes.c_size_t(0), ctypes.c_uint32(1))  # LANDLOCK_CREATE_RULESET_VERSION
            _abi_version = max(0, int(v))
        except Exception:
            _abi_version = 0
    return _abi_version


def available() -> bool:
    """True if the running kernel supports Landlock (ABI probe; cached)."""
    return _abi() > 0


def _refer() -> int:
    return _REFER if _abi() >= 2 else 0


def enabled() -> bool:
    """Sandboxing is on unless ARTISAN3D_SANDBOX is a falsy value."""
    return os.getenv("ARTISAN3D_SANDBOX", "1").strip().lower() not in ("0", "false", "no", "off", "")


def restrict_writes_to(dirs) -> None:
    """Irreversibly restrict THIS process so writes are permitted only beneath `dirs`.
    Raises OSError if the ruleset cannot be built/applied."""
    libc = ctypes.CDLL(None, use_errno=True)

    def _sc(n, *a):
        return libc.syscall(ctypes.c_long(n), *a)

    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS)")
    attr = struct.pack("<QQ", _WRITE_ACCESS | _refer(), 0)  # handled_access_fs, handled_access_net
    rs = _sc(_NR_create_ruleset, ctypes.create_string_buffer(attr, len(attr)),
             ctypes.c_size_t(len(attr)), ctypes.c_uint32(0))
    if rs < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset")
    try:
        for d in dirs:
            try:
                fd = os.open(d, os.O_PATH | os.O_CLOEXEC)
            except OSError:
                continue  # a writable root that doesn't exist here is simply skipped
            pb = struct.pack("<Qi", _WRITE_ACCESS | _refer(), fd)  # landlock_path_beneath_attr (packed)
            rc = _sc(_NR_add_rule, ctypes.c_int(rs), ctypes.c_uint32(_RULE_PATH_BENEATH),
                     ctypes.create_string_buffer(pb, len(pb)), ctypes.c_uint32(0))
            os.close(fd)
            if rc < 0:
                raise OSError(ctypes.get_errno(), f"landlock_add_rule({d})")
        if _sc(_NR_restrict_self, ctypes.c_int(rs), ctypes.c_uint32(0)) < 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self")
    finally:
        os.close(rs)


#: Environment variables that name a model or JIT cache dir.
CACHE_ENV = ("HF_HOME", "HF_HUB_CACHE", "HF_MODULES_CACHE", "TRANSFORMERS_CACHE", "TORCH_HOME",
             "XDG_CACHE_HOME", "TRITON_CACHE_DIR")


def writable_roots(env=None) -> list[str]:
    """The dirs a sandboxed subprocess may write to: OUTPUT_DIR (the run's tree) plus the temp,
    GPU-device, and cache dirs that GPU/ML code needs — so the sandbox constrains without breaking
    torch/CUDA/Blender. Everything else (the repo, the rest of $HOME) is read-only.

    `ARTISAN3D_SANDBOX_NO_OUTPUT_ROOT=1` drops OUTPUT_DIR from that list, leaving the caller to
    grant a narrow scratch dir through `ARTISAN3D_SANDBOX_WRITABLE`. Landlock is ALLOW-ONLY over
    `path_beneath` — a file inside a granted directory cannot be excepted — so withholding the root
    is the only way to put a shared record such as `instances.json` out of a fork's reach. Used by
    a caller whose child returns its results for the parent to commit.

    Reads `env` (default `os.environ`) so a CALLER can narrow one subprocess without mutating the
    process it is running in — `wrap` passes the same env it is about to hand the child, which is
    the only way the two can agree on what that child may write.
    """
    env = os.environ if env is None else env
    output_dir = env.get("OUTPUT_DIR", "")
    home = os.path.expanduser("~")
    roots = [
        "/tmp", "/dev/shm", "/dev",  # temp + GPU device nodes (CUDA opens /dev/nvidia* O_RDWR)
        # /proc is REQUIRED for CUDA: without it `cudaGetDeviceCount` fails with error 304 ("OS
        # call failed") in every sandboxed child, so a forked script cannot touch the GPU at all
        # (/sys, /run, /var/tmp make no difference). It is a kernel interface, not on-disk state,
        # so granting it protects nothing this sandbox exists to protect: the repo tree and the
        # run's records are untouched by it.
        "/proc",
        os.path.join(home, ".cache"),   # torch hub / HuggingFace / pip / fontconfig
        os.path.join(home, ".triton"),  # triton JIT
        os.path.join(home, ".nv"),      # nvidia compute cache
        # Dr.Jit's kernel cache + its OptiX disk cache, which Mitsuba writes on every render. Not
        # optional politeness: an unwritable `~/.drjit/optix7cache.db` makes Dr.Jit ABORT the
        # process (OPTIX_ERROR_DISK_CACHE_PERMISSION_ERROR), so a sandboxed check that renders
        # returns no photometric number at all. Same class as .triton/.nv: a JIT cache, not on-disk run state.
        os.path.join(home, ".drjit"),
        os.path.join(home, ".config"),  # matplotlib and friends
        # flex_gemm (Trellis2's sparse conv) saves its triton autotune cache here; unwritable, a
        # Trellis2 run dies on its first conv.
        os.path.join(home, ".flex_gemm"),
    ]
    for d in (".cache", ".triton", ".nv", ".drjit", ".config", ".flex_gemm"):
        # Landlock grants only a dir that exists; a cache made later would be unwritable.
        try:
            os.makedirs(os.path.join(home, d), exist_ok=True)
        except OSError:
            pass
    if env.get("ARTISAN3D_SANDBOX_NO_OUTPUT_ROOT", "").strip() not in ("1", "true", "yes"):
        roots.insert(0, output_dir)
    run_user = f"/run/user/{os.getuid()}"
    if os.path.isdir(run_user):
        roots.append(run_user)
    # The model caches the environment names, which need not sit under ~/.cache (HF_HOME may
    # point outside HOME): RMBG-2.0 writes its remote-code modules there.
    roots += [env.get(k, "") for k in CACHE_ENV]
    roots += [p for p in env.get("ARTISAN3D_SANDBOX_WRITABLE", "").split(os.pathsep) if p]
    seen, out = set(), []
    for r in roots:
        if not r:            # an unset variable: abspath("") would grant the current directory
            continue
        r = os.path.abspath(r)
        if r not in seen and os.path.isdir(r):
            seen.add(r)
            out.append(r)
    return out


def wrap(argv, env=None):
    """Return (argv, env) that runs `argv` (a command list) under the Landlock write-sandbox.

    When sandboxing is disabled or Landlock is unavailable, returns `argv` unchanged (fail-open),
    so callers can wrap unconditionally. The returned command runs with shell=False."""
    env = dict(os.environ if env is None else env)
    argv = list(argv)
    if not enabled() or not available():
        return argv, env
    env["_ARTISAN3D_SANDBOX_ROOTS"] = os.pathsep.join(writable_roots(env))
    return [sys.executable, os.path.abspath(__file__), "--", *argv], env


# ── the session's READ allow-list ───────────────────────────────────────────────────────────
_READ_FILE, _READ_DIR = 1 << 2, 1 << 3

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
SYSTEM_ROOTS = ("/usr", "/lib", "/lib32", "/lib64", "/libx32", "/bin", "/sbin", "/etc", "/opt",
                "/run", "/tmp", "/dev", "/proc", "/sys")
#: Under $HOME: Claude Code's own files, the model/JIT caches (`writable_roots`' list plus Isaac
#: Sim's Omniverse dirs), the shell/git rc files the Bash tool and git read at start, and Blender
#: (read and run, never written).
HOME_ENTRIES = (".claude", ".claude.json", ".local/share/claude", ".local/state/claude",
                ".local/bin", ".cache", ".config", ".nv", ".triton", ".drjit", ".flex_gemm",
                ".local/share/ov", ".nvidia-omniverse", ".bashrc", ".profile", ".bash_profile",
                ".gitconfig", "blender-5.1.0-linux-x64")
#: Cache dirs made before the ruleset is applied: Landlock grants only what exists, and a cache
#: created later would be write-only.
HOME_CACHES = (".cache", ".config", ".nv", ".triton", ".drjit", ".flex_gemm", ".local/share/ov",
               ".nvidia-omniverse", ".local/state/claude")


def _conda_roots() -> list:
    """The conda install the interpreter belongs to (every env, e.g. COSMOS_PY's), else its prefix."""
    out = []
    for p in {os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix)}:
        parent = os.path.dirname(p)
        out.append(os.path.dirname(parent) if os.path.basename(parent) == "envs" else p)
    return out


def _linked_targets(dirs, depth: int = 2) -> list[str]:
    """Where the symlinked dirs within `dirs` (to `depth` levels) point. Landlock checks the
    resolved path, so a cache dir linked elsewhere (~/.cache/huggingface/hub -> the checkpoint
    store) is unreadable unless its target is listed too."""
    out, level = [], [d for d in dirs if os.path.isdir(d)]
    for _ in range(depth):
        nxt = []
        for d in level:
            try:
                entries = list(os.scandir(d))
            except OSError:
                continue
            for e in entries:
                if e.is_symlink() and os.path.isdir(e.path):
                    out.append(os.path.realpath(e.path))
                elif e.is_dir(follow_symlinks=False):
                    nxt.append(e.path)
        level = nxt
    return out


def readable_roots(env=None) -> list[str]:
    """Every path the session may read. Paths that do not exist are left out."""
    env = os.environ if env is None else env
    home = os.path.expanduser("~")
    roots = [env.get("OUTPUT_DIR", "")]
    hidden = {os.path.abspath(p) for p in env.get("ARTISAN3D_SANDBOX_HIDDEN", "").split(os.pathsep) if p}
    roots += [p for p in (os.path.join(REPO, name) for name in sorted(os.listdir(REPO))) if p not in hidden]
    roots += _conda_roots() + list(SYSTEM_ROOTS)
    roots += [os.path.join(home, e) for e in HOME_ENTRIES]
    roots += _linked_targets([os.path.join(home, e) for e in HOME_CACHES])
    roots += [env.get(k, "") for k in CACHE_ENV]
    roots += [p for p in env.get("ARTISAN3D_SANDBOX_READABLE", "").split(os.pathsep) if p]
    seen, out = set(), []
    for r in roots:
        if not r:
            continue
        r = os.path.abspath(r)
        if r not in seen and os.path.exists(r):
            seen.add(r)
            out.append(r)
    return out


def import_root(env=None) -> str:
    """A dir of links to the repo's top-level entries, for PYTHONPATH.

    Python imports a package by LISTING its sys.path dir, and the repo root is not on the
    allow-list (its entries are). This dir lists them, and each link resolves to the real entry
    (realpath(__file__) still names the repo)."""
    import hashlib

    root = os.path.join("/tmp", f"artisan3d-pyroot-{os.getuid()}",
                        hashlib.sha1(REPO.encode()).hexdigest()[:10])
    os.makedirs(root, exist_ok=True)
    keep = {os.path.basename(r) for r in readable_roots(env) if os.path.dirname(r) == REPO}
    for name in os.listdir(root):
        if name not in keep:
            os.unlink(os.path.join(root, name))
    for name in keep:
        link = os.path.join(root, name)
        if not os.path.islink(link):
            try:
                os.symlink(os.path.join(REPO, name), link)
            except FileExistsError:   # another session made it first
                pass
    return root


def restrict_reads_to(paths) -> None:
    """Irreversibly restrict THIS process so reads are permitted only beneath `paths` (a file
    path grants that file). Raises OSError if the ruleset cannot be built/applied."""
    libc = ctypes.CDLL(None, use_errno=True)

    def _sc(n, *a):
        return libc.syscall(ctypes.c_long(n), *a)

    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS)")
    attr = struct.pack("<QQ", _READ_FILE | _READ_DIR | _refer(), 0)
    rs = _sc(_NR_create_ruleset, ctypes.create_string_buffer(attr, len(attr)),
             ctypes.c_size_t(len(attr)), ctypes.c_uint32(0))
    if rs < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset")
    try:
        # REFER everywhere: renames work as before; reads stay bounded by the rules below.
        rules = [("/", _refer())] if _refer() else []
        for p in paths:
            rules.append((p, _READ_FILE | _READ_DIR if os.path.isdir(p) else _READ_FILE))
        for p, access in rules:
            try:
                fd = os.open(p, os.O_PATH | os.O_CLOEXEC)
            except OSError:
                continue
            pb = struct.pack("<Qi", access, fd)
            rc = _sc(_NR_add_rule, ctypes.c_int(rs), ctypes.c_uint32(_RULE_PATH_BENEATH),
                     ctypes.create_string_buffer(pb, len(pb)), ctypes.c_uint32(0))
            os.close(fd)
            if rc < 0:
                raise OSError(ctypes.get_errno(), f"landlock_add_rule({p})")
        if _sc(_NR_restrict_self, ctypes.c_int(rs), ctypes.c_uint32(0)) < 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self")
    finally:
        os.close(rs)


def _reads_main(cmd) -> int:
    """`--reads`: apply the read allow-list, then exec `cmd`. Fails closed."""
    if enabled():
        home = os.path.expanduser("~")
        for d in HOME_CACHES:
            os.makedirs(os.path.join(home, d), exist_ok=True)
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [import_root()] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
        # Claude Code replaces ~/.claude.json by RENAME, and a Landlock rule on a file holds its
        # inode: after the first save the session can no longer read its own config. Inside
        # ~/.claude (a dir rule) every new inode is covered. Settings, credentials, transcripts
        # and plugins already live there; only the global json moves, seeded once from the old.
        if not os.environ.get("CLAUDE_CONFIG_DIR"):
            cfg = os.path.join(home, ".claude")
            os.makedirs(cfg, exist_ok=True)
            seed, dest = os.path.join(home, ".claude.json"), os.path.join(cfg, ".claude.json")
            if os.path.exists(seed) and not os.path.exists(dest):
                import shutil

                shutil.copy2(seed, dest)
            os.environ["CLAUDE_CONFIG_DIR"] = cfg
        try:
            if not available():
                raise OSError("Landlock is not available on this kernel")
            restrict_reads_to(readable_roots())
        except OSError as e:
            os.write(2, f"[sandbox] could not apply the read allow-list ({e}); not starting "
                        f"{cmd[0]}. ARTISAN3D_SANDBOX=0 starts it unrestricted.\n".encode())
            return 3
    try:
        os.execvp(cmd[0], cmd)
    except OSError as e:
        os.write(2, f"[sandbox] exec {cmd!r} failed: {e}\n".encode())
        return 127
    return 0


#: A fork run straight from Bash is killed after this long (SIGALRM, armed before the exec and
#: inherited by it): a hung fork otherwise holds its GPU until the session ends. A tool that wraps
#: its own child (`wrap`) keeps its own timeout instead.
FORK_TIMEOUT_S = 480


def _main(args) -> int:
    """Exec shim: apply the ruleset, then exec the command after '--'. The roots are the ones `wrap`
    computed for this child ($_ARTISAN3D_SANDBOX_ROOTS), else — run straight from Bash — this
    process's own `writable_roots`, and the fork's clock (`FORK_TIMEOUT_S`) is armed."""
    if "--" not in args:
        os.write(2, b"[sandbox] usage: sandbox.py [--reads] -- <cmd> [args...]\n")
        return 2
    cmd = args[args.index("--") + 1:]
    if not cmd:
        return 2
    if "--reads" in args[:args.index("--")]:
        return _reads_main(cmd)
    roots = [p for p in os.getenv("_ARTISAN3D_SANDBOX_ROOTS", "").split(os.pathsep) if p]
    try:
        if enabled():
            restrict_writes_to(roots or writable_roots())
    except OSError as e:
        os.write(2, f"[sandbox] could not apply Landlock ({e}); ".encode())
        if os.getenv("ARTISAN3D_SANDBOX", "1").strip().lower() == "strict":
            os.write(2, b"strict mode -> refusing to run.\n")
            return 3
        os.write(2, b"running WITHOUT the sandbox.\n")
    if not roots:
        import signal

        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(FORK_TIMEOUT_S)  # survives exec; SIGALRM's default action ends the fork
    try:
        os.execvp(cmd[0], cmd)  # replaces this process; the ruleset is inherited across exec
    except OSError as e:
        os.write(2, f"[sandbox] exec {cmd!r} failed: {e}\n".encode())
        return 127
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
