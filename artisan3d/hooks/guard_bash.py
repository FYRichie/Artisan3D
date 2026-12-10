#!/usr/bin/env python3
"""PreToolUse guard for the Bash tool of the Artisan3D plugin (artisan3d).

Reads the hook JSON on stdin. Exit 0 with no output allows the command (the normal permission
flow still applies); exit 2 with the reason on stderr denies it (Claude reads the reason).

Policy (agents may read every tool and check script):
  W. Nothing under the repository or Blender (~/blender-5.1.0-linux-x64) is writable: redirections into it, rm/mv/cp/ln/mkdir/touch/
     tee/chmod/sed -i/perl -i/dd of=/editors/tar -x/unzip/curl -o/wget on a repo path, git
     commands that change the repo or its refs, package installs, and the env setup scripts are
     refused. A tool run needs OUTPUT_DIR set outside the repo.
  S. Code the agent wrote runs behind the Landlock write sandbox: `python <a file outside the
     repo>` (a fork, a script under the run or /tmp), inline code (`python -c`, `perl -e`, an awk
     program that writes or spawns, `find -exec`), a script read from stdin (`python -`, a bare
     `bash` fed by a pipe or heredoc), a shell script or `source` outside the repo, and an
     executable under the run, /tmp or the caches are refused unless they are the command after
         python artisan3d/tools/shared/sandbox.py -- <cmd>
     and no command may name the sandbox's switches (ARTISAN3D_SANDBOX*). Claude Code's own Bash
     sandbox is not used: it hides the GPUs from every tool run that is not a bare command.
  D. Under the run's output dir an agent's own Bash writes only `.py` files (and makes folders):
     records, masks and maps are written by the tools and forks, never by hand; chmod / chown
     there are refused.
  F. Every command runs in the foreground and returns its result to its caller: a job left running
     after the call returns (a trailing `&` with no `wait` after it in the same command, nohup,
     setsid, disown, a detached tmux/screen, systemd-run, at) is refused, and so is `sleep`
     (an agent refused a background job would otherwise sleep, waiting for a job that never
     started).
  Everything else is allowed, including reading every file of the repo the read list allows.

Plain Python 3 standard library; no imports from the repo.
"""

from __future__ import annotations

import ast
import glob
import json
import os
import re
import shlex
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
PLUGIN = os.path.dirname(HERE)                    # <repo>/artisan3d
REPO = os.path.dirname(PLUGIN)                 # <repo>
TOOLS = os.path.join(PLUGIN, "tools")
PLUGIN_LIB = os.path.join(PLUGIN, "lib")
VERIFICATION = os.path.join(PLUGIN, "verification")
#: Trees no command may read: none (agents read every tool and check script).
PROTECTED = ()
#: readable inside a protected tree: the example check scripts the agents fork,
#: verification/step/<stage>/quality/**.
STEP = os.path.join(VERIFICATION, "step")


def _readable(path: str) -> bool:
    if not _under(path, STEP):
        return False
    parts = os.path.relpath(path, STEP).split(os.sep)
    return len(parts) >= 2 and parts[1] == "quality"

MSG_READ = (
    "Blocked: this command reads or touches the source of the static tools "
    "(artisan3d/tools/) or the library (artisan3d/lib/). Those files can only be run, "
    "from the repo root, as `python artisan3d/tools/<stage>/<tool>.py [flags]` "
    "(`--help` prints a tool's flags). To learn what a tool does, read "
    "artisan3d/skills/<stage>/SKILL.md. To change how something is computed, copy "
    "a forkable script from artisan3d/forkable/<stage>/ into the run's output dir ($OUTPUT_DIR), edit "
    "the copy there, and run the copy."
)
MSG_WRITE = (
    "Blocked: this command writes into the repository ({where}). Nothing under " + REPO +
    " is writable during a run. Write under the run's output dir ($OUTPUT_DIR) or /tmp "
    "instead; to change a forkable script, copy it from artisan3d/forkable/<stage>/ into $OUTPUT_DIR "
    "and edit the copy."
)
MSG_GIT = (
    "Blocked: `git {sub}` changes the repository or prints repository source; git writes and "
    "content reads are not available during a run. Record what you need under $OUTPUT_DIR."
)
SHIM = "artisan3d/tools/shared/sandbox.py"
MSG_FORK = (
    "Blocked: {script} is code written during the run, and such code runs only behind the write "
    "sandbox (it may write under $OUTPUT_DIR, /tmp and the GPU caches; it keeps the GPU). Run it as\n"
    "    python " + SHIM + " -- python {script} [args]"
)
MSG_CODE = (
    "Blocked: {what} is code written during the run, and such code runs only behind the write "
    "sandbox (it may write under $OUTPUT_DIR, /tmp and the GPU caches; it keeps the GPU). Run the "
    "same command after the shim:\n"
    "    python " + SHIM + " -- {example}"
)
MSG_SANDBOX = "Blocked: the write sandbox's settings (ARTISAN3D_SANDBOX*) are not changed during a run."
MSG_ROSTER = (
    "Blocked: {tool} is not one of your tools. Your map ({map}) lists what you hold; what another "
    "role does is asked of that role.")
MSG_RUN_WRITE = (
    "Blocked: `{cmd}` would write {target}, which is not a .py file, under the run's output dir. "
    "Records, masks and maps there are written by the tools and forks that own them; data of your "
    "own goes under /tmp.")
#: the lighting stage's records: written by the tools that own them, never by code written during
#: the run (rule D, second paragraph). Not wired: `analyze` is never called with records=True.
LIGHTING_RECORDS = ("lighting.json", "env.exr", "emission.png", "emission_mask.png")
_RECORD_RE = re.compile(r"(?<![A-Za-z0-9_.-])(" + "|".join(re.escape(r) for r in LIGHTING_RECORDS)
                        + r")(?![A-Za-z0-9_])")
MSG_RECORD = (
    "Blocked: {what} names {name}, a lighting record. The records under lighting/ ("
    + ", ".join(LIGHTING_RECORDS) + ") are written only by the lighting tools (add_light_source, "
    "remove_light_source, fill_region --channel glow, estimate_hdri, record_sun, fit_sun_direction "
    "--record, solve_program); code written during the run names none of them. A program reads and "
    "changes them through `artisan3d.lib.lighting`.")
MSG_ROOM_SRC = (
    "Blocked: `{cmd}` would write {target}, the room's source. room.py is changed only through "
    "edit_room (--old_string / --new_string / --record), which records the change, builds it and "
    "saves it as a version; revert_to restores an earlier one.")
MSG_SEAL = (
    "Blocked: `{cmd}` changes permissions under the run's output dir. A sealed record or check "
    "script stays sealed: to measure differently, author a new gate.")
MSG_DETACH = (
    "Blocked: {what} leaves a job running after this call returns. Commands run in the foreground "
    "and return their result to you; a Bash call may take up to 90 minutes. Run the same command "
    "without it. Several jobs at once are fine as `a & b & wait`, which returns when all of them end."
)
MSG_SLEEP = (
    "Blocked: `sleep` waits on nothing here. No job of yours runs in the background, so nothing "
    "finishes while you wait: run the work itself, in the foreground, and its result comes back "
    "when it is done.")
MSG_ENV = (
    "Blocked: the Python environment is fixed and nothing may be installed or removed. If a "
    "dependency is missing, stop and report it."
)


class Deny(Exception):
    pass


# ----------------------------------------------------------------------------------- roster

SKILLS = os.path.join(PLUGIN, "skills")
_STAGES = ("object_3d", "background", "texture", "lighting", "transformation")
#: How any role runs a fork; never a role's own judgment.
_ALWAYS = {"sandbox"}


def agent_of(data: dict) -> str:
    """`artisan3d:texture` → `texture`; the main session (no
    agent_type) is the planner."""
    return str(data.get("agent_type") or "").rsplit(":", 1)[-1].strip() or "planner"


def _stage_role(agent: str):
    if agent == "planner":
        return "goal_agent", "planner"
    head, _, role = agent.rpartition("-")
    stage = head.replace("-", "_")
    return (stage, role) if stage in _STAGES and role in ("orchestrator", "designer", "critic") else ("", "")


def _cli_tools(folder: str) -> set:
    """The tools in tools/<folder>/: scripts with a command line (library modules have none)."""
    out = set()
    for f in glob.glob(os.path.join(TOOLS, folder, "*.py")):
        try:
            with open(f, encoding="utf-8") as fh:
                if "argparse" in fh.read() or os.path.basename(f) == "sandbox.py":
                    out.add(os.path.basename(f)[:-3])
        except OSError:
            continue
    return out


def roster(agent: str):
    """(map path, the tool names the role holds), or (None, None) for an agent of no stage role."""
    stage, role = _stage_role(agent)
    if not stage:
        return None, None
    path = os.path.join(SKILLS, stage, "goal-agent" if agent == "planner" else agent, "SKILL.md")
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return path, set()
    m = re.search(r"^## Tools you hold[^\n]*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    para = (m.group(1).strip().split("\n\n")[0]) if m else ""
    return path, set(re.findall(r"[a-z_][a-z0-9_]*", para))


def _check_tool(script: str, args: list, agent: str) -> None:
    """Every agent may run every tool (one agent per stage holds its whole tool set)."""
    return None


def _under(p: str, root: str) -> bool:
    if root == "/":
        return True
    return p == root or p.startswith(root.rstrip("/") + "/")


_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")


def _expand(s: str, env: dict) -> str:
    def sub(m):
        name = m.group(1) or m.group(2)
        return env[name] if name in env else m.group(0)

    return _VAR_RE.sub(sub, s)


_GLOB_CHARS = set("*?[")


def _forms(piece: str, cwd: str, env: dict) -> set:
    """Absolute spellings a piece of a command can refer to: normalised, symlink-resolved, and
    every glob match."""
    s = _expand(piece, env)
    if s.startswith("~"):
        s = os.path.expanduser(s)
    if not os.path.isabs(s):
        s = os.path.join(cwd, s)
    out = {os.path.normpath(s), os.path.realpath(s)}
    if _GLOB_CHARS & set(s):
        try:
            for i, m in enumerate(glob.iglob(s, recursive=True)):
                if i > 5000:
                    break
                out.add(os.path.normpath(m))
                out.add(os.path.realpath(m))
        except (OSError, re.error):
            pass
        head = re.split(r"[*?\[]", s, 1)[0]
        if head:
            out.add(os.path.normpath(os.path.dirname(head) if not head.endswith("/") else head))
    return out


def _textual_protected(piece: str) -> bool:
    """No tree is protected from reading."""
    return False


def _is_protected(piece: str, cwd: str, env: dict) -> bool:
    if _textual_protected(piece):
        return True
    forms = [f for f in _forms(piece, cwd, env) if not _readable(f)]
    return any(_under(f, r) for f in forms for r in PROTECTED)


def _is_ancestor_of_protected(piece: str, cwd: str, env: dict) -> bool:
    return any(_under(r, f) or _under(f, r) for f in _forms(piece, cwd, env) for r in PROTECTED)


def _in_run(piece: str, cwd: str, env: dict) -> bool:
    """Under the run's output dir (OUTPUT_DIR), when one is set outside the repo."""
    out = env.get("OUTPUT_DIR", "")
    if not out or not os.path.isabs(out) or _under(os.path.realpath(out), REPO):
        return False
    roots = {os.path.normpath(out), os.path.realpath(out)}
    return any(_under(f, r) for f in _forms(piece, cwd, env) for r in roots)


def _is_room_src(piece: str, cwd: str, env: dict) -> bool:
    """The room is built in Blender and exported by its tool: no source file to protect."""
    return False


def _check_run_writes(cmd: str, args: list, targets: list, cwd: str, env: dict) -> None:
    """Rule D: under the run, an agent's own Bash writes .py files only (never room.py), and
    changes no mode."""
    hits = [t for t in targets
            if (t == "CWD" and _in_run(cwd, cwd, env)) or (t != "CWD" and _in_run(t, cwd, env))]
    if not hits:
        return
    for t in hits:
        if t != "CWD" and _is_room_src(t, cwd, env):
            raise Deny(MSG_ROOM_SRC.format(cmd=cmd, target=t))
    if cmd in ("chmod", "chown", "chgrp", "chattr", "setfacl"):
        raise Deny(MSG_SEAL.format(cmd=cmd))
    if cmd == "mkdir":
        return
    for t in hits:
        if t == "CWD":
            raise Deny(MSG_RUN_WRITE.format(cmd=cmd, target=f"files in {cwd}"))
        full = next(iter(_forms(t, cwd, env)))
        if cmd in _DEST_WRITERS | {"mv"} and (os.path.isdir(full) or t.endswith("/")):
            srcs = [a for a in _positionals(args, frozenset({"-t", "--target-directory", "-S",
                                                              "--suffix", "-m", "--mode"})) if a != t]
            if all(a.endswith(".py") for a in srcs):
                continue
        if not _expand(t, env).endswith(".py"):
            raise Deny(MSG_RUN_WRITE.format(cmd=cmd, target=t))


#: Never written during a run: the repo, and Blender (read and run only).
NO_WRITE = (REPO, os.path.realpath(os.path.expanduser("~/blender-5.1.0-linux-x64")))


def _in_repo(piece: str, cwd: str, env: dict) -> bool:
    return any(_under(f, r) for f in _forms(piece, cwd, env) for r in NO_WRITE)


def _overlaps_repo(piece: str, cwd: str, env: dict) -> bool:
    return any(_under(f, r) or _under(r, f) for f in _forms(piece, cwd, env) for r in NO_WRITE)


_SPLIT_RE = re.compile(r"[\s'\"`,;:=(){}<>|&!]+")


def _pieces(token: str, env: dict) -> list:
    """Path-like fragments inside one shell word (also inside quoted code)."""
    s = _expand(token, env)
    return [p for p in _SPLIT_RE.split(s) if p and not p.startswith("-") and p != "$"]


# --------------------------------------------------------------------------------- parsing


def _strip_heredocs(cmd: str):
    """Remove heredoc bodies from the command text. Returns (text, [(body, fed_to_interp)])."""
    lines = cmd.split("\n")
    out, bodies, i = [], [], 0
    hd = re.compile(r"(?<!<)<<(?!<)(-?)\s*(['\"]?)\\?([A-Za-z_][A-Za-z0-9_.-]*)\2")
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        interp = bool(re.search(r"\b(python[0-9.]*|bash|sh|zsh|perl|ruby|node)\b[^|;&]*<<", line))
        for m in hd.finditer(line):
            dash, delim = m.group(1), m.group(3)
            body = []
            while i < len(lines):
                cand = lines[i].lstrip("\t") if dash else lines[i]
                i += 1
                if cand == delim:
                    break
                body.append(lines[i - 1])
            bodies.append(("\n".join(body), interp))
    return "\n".join(out), bodies


def _tokens(cmd: str) -> list:
    lex = shlex.shlex(cmd, posix=True, punctuation_chars=";&|<>()\n")
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    lex.commenters = ""
    return list(lex)


_PUNCT = set(";&|<>()\n")


def _is_op(tok: str) -> bool:
    return bool(tok) and set(tok) <= _PUNCT


def _segments(tokens: list):
    """Split into simple commands. Each: dict(words, redirs=[(op, target)], sep_after)."""
    segs, cur = [], {"words": [], "redirs": [], "sep": ""}
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if _is_op(t) and ("<" in t or ">" in t) and "(" not in t and ")" not in t:
            target = tokens[i + 1] if i + 1 < len(tokens) and not _is_op(tokens[i + 1]) else ""
            # `2>/dev/null` lexes as "2", ">", "/dev/null": the digits are the redirected file
            # descriptor, not a word of the command (else `cp a /tmp/ 2>/dev/null` reads
            # as a copy to a file named 2 in the repo)
            if cur["words"] and cur["words"][-1].isdigit():
                cur["words"].pop()
            cur["redirs"].append((t, target))
            i += 2 if target else 1
            continue
        if _is_op(t):
            cur["sep"] = t
            segs.append(cur)
            cur = {"words": [], "redirs": [], "sep": ""}
            i += 1
            continue
        if t in ("$", "`"):
            i += 1
            continue
        cur["words"].append(t)
        i += 1
    segs.append(cur)
    return [s for s in segs if s["words"] or s["redirs"]]


_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.S)
_PY_RE = re.compile(r"^python(\d+(\.\d+)?)?$")
_PY_FLAGS_NOVAL = {"-u", "-B", "-O", "-OO", "-E", "-s", "-S", "-I", "-q", "-b", "-bb", "-v"}
_PY_FLAGS_VAL = {"-W", "-X"}


def _unwrap(words: list, env: dict):
    """Strip leading assignments and wrapper commands. Returns (words, assigned_values, xargs)."""
    words = list(words)
    assigned, xargs = [], False
    changed = True
    while changed and words:
        changed = False
        while words and _ASSIGN_RE.match(words[0]):
            name, val = _ASSIGN_RE.match(words[0]).groups()
            env[name] = _expand(val, env)
            assigned.append(val)
            words.pop(0)
            changed = True
        if not words:
            break
        w0 = os.path.basename(words[0])
        if w0 == "env":
            words.pop(0)
            while words and words[0].startswith("-"):
                opt = words.pop(0)
                if opt in ("-u", "--unset", "-C", "--chdir", "-S", "--split-string") and words:
                    words.pop(0)
            changed = True
        elif w0 == "timeout":
            words.pop(0)
            while words and words[0].startswith("-"):
                opt = words.pop(0)
                if opt in ("-s", "--signal", "-k", "--kill-after") and words:
                    words.pop(0)
            if words:
                words.pop(0)  # duration
            changed = True
        elif w0 in ("nice", "ionice", "stdbuf", "nohup", "time", "command", "builtin", "exec",
                    "noglob", "setsid", "chronic", "unbuffer", "sudo", "doas"):
            words.pop(0)
            while words and words[0].startswith("-"):
                opt = words.pop(0)
                if opt in ("-n", "-c", "-p", "-u", "-g") and words and not words[0].startswith("-"):
                    words.pop(0)
            changed = True
        elif w0 in ("conda", "mamba", "micromamba") and len(words) > 1 and words[1] == "run":
            # `conda run -n artisan3d python ...` runs its argument as the command.
            words = words[2:]
            while words and words[0].startswith("-"):
                opt = words.pop(0)
                if opt in ("-n", "--name", "-p", "--prefix", "--cwd") and words:
                    words.pop(0)
            changed = True
        elif w0 == "xargs":
            xargs = True
            words.pop(0)
            while words and words[0].startswith("-"):
                opt = words.pop(0)
                if opt in ("-I", "-n", "-P", "-d", "-L", "-s", "-E", "-a", "--arg-file",
                           "--delimiter", "--max-args", "--max-procs") and words:
                    words.pop(0)
            changed = True
    return words, assigned, xargs


def _positionals(args: list, takes_value=frozenset()) -> list:
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if a == "--":
            out.extend(args[i + 1:])
            break
        if a.startswith("-") and len(a) > 1:
            if a in takes_value:
                i += 1
        else:
            out.append(a)
        i += 1
    return out


def _tool_script_index(words: list, cwd: str, env: dict):
    """Index of the script if `words` is <python> [flags] artisan3d/<tools|verification>/**.py ..."""
    if not words or not _PY_RE.match(os.path.basename(words[0])):
        return None
    i = 1
    while i < len(words) and (words[i] in _PY_FLAGS_NOVAL or words[i] in _PY_FLAGS_VAL):
        i += 2 if words[i] in _PY_FLAGS_VAL else 1
    if i >= len(words):
        return None
    script = _expand(words[i], env)
    if script.startswith("-") or ".." in script.split("/") or not script.endswith(".py"):
        return None
    if _GLOB_CHARS & set(script):
        return None
    if script.startswith("~"):
        script = os.path.expanduser(script)
    full = os.path.normpath(script if os.path.isabs(script) else os.path.join(cwd, script))
    runnable = (TOOLS, VERIFICATION)
    if not any(_under(full, r) and _under(os.path.realpath(full), r) for r in runnable):
        return None
    return i


def _outside_script(words: list, cwd: str, env: dict):
    """The script `words` runs if it is `<python> [flags] <file>` and the file is not one of the
    repo's own (every spelling of it resolves under the repo); else None."""
    if not words or not _PY_RE.match(os.path.basename(words[0])):
        return None
    i = 1
    while i < len(words) and (words[i] in _PY_FLAGS_NOVAL or words[i] in _PY_FLAGS_VAL):
        i += 2 if words[i] in _PY_FLAGS_VAL else 1
    if i >= len(words) or words[i].startswith("-"):
        return None   # -c / -m / - / a REPL: no file of the run's
    forms = _forms(words[i], cwd, env)
    if forms and all(_under(f, REPO) for f in forms) and "$" not in _expand(words[i], env):
        return None
    return words[i]


_INTERPS = {"perl", "ruby", "node", "nodejs", "php", "lua", "Rscript", "julia", "tclsh", "osascript"}
_PY_INFO = {"-V", "--version", "-h", "--help"}
_AWKS = {"awk", "gawk", "mawk", "nawk"}
#: an awk program that writes a file or starts a command: system(), print > "f", print | "cmd".
_AWK_IO = re.compile(r"\bsystem\s*\(|>>?\s*\"|\|&?\s*\"|\bgetline\b")
_FIND_EXEC = {"-exec", "-execdir", "-ok", "-okdir"}


def _shell_code_index(words: list):
    """Index of the code string of `bash -c <code>` (also `-lc`, `-e -c`, ...), else None."""
    i, has_c = 1, False
    while i < len(words) and words[i][:1] in ("-", "+") and words[i] not in ("-", "--"):
        if not words[i].startswith("--") and "c" in words[i][1:]:
            has_c = True
        i += 2 if words[i] in ("-o", "+o", "-O", "+O") else 1
    return i if has_c and i < len(words) else None


def _writable_roots(env: dict) -> list:
    """Where an agent can put a file it then executes: the run, the temp dirs, the caches."""
    home = os.path.expanduser("~")
    roots = ["/tmp", "/var/tmp", "/dev/shm", os.path.join(home, ".cache"), os.path.join(home, ".drjit")]
    out = env.get("OUTPUT_DIR", "")
    return roots + ([out] if out else [])


def _unsandboxed_code(words: list, cwd: str, env: dict):
    """(what, example) if `words` runs code written during the run outside the shim — inline
    (`python -c`, `perl -e`, an awk program that writes or spawns), a script read from stdin
    (`python -`, a bare `bash` or `python` fed by a pipe or heredoc), a script file outside the
    repo, or an executable under a writable dir; else None. The shim's own call never matches:
    its script is a repo tool, so the command after its `--` is an argument here."""
    if not words:
        return None
    cmd = os.path.basename(words[0])
    args = words[1:]
    whole = " ".join(shlex.quote(w) for w in words)
    if "/" in words[0]:
        exe = _expand(words[0], env)
        exe = os.path.normpath(exe if os.path.isabs(exe) else os.path.join(cwd, exe))
        if any(_under(exe, r) or _under(os.path.realpath(exe), r) for r in _writable_roots(env)):
            return words[0], whole
    if _PY_RE.match(cmd):
        i = 0     # the interpreter's own flags, up to the script
        while i < len(args) and args[i].startswith("-") and args[i] != "-":
            if args[i] == "-c" or (not args[i].startswith("--") and args[i].endswith("c")):
                return "inline Python (`-c`)", whole
            if args[i] == "-m" or args[i] in _PY_INFO:
                return None
            i += 2 if args[i] in _PY_FLAGS_VAL else 1
        if i >= len(args) or args[i] == "-":
            return "Python read from stdin", whole
        return None    # a file: _outside_script decides
    if cmd in _SHELLS:
        i = 0     # the shell's own options, up to the script
        while i < len(args) and args[i][:1] in ("-", "+") and args[i] not in ("-", "--"):
            if "c" in args[i][1:] and not args[i].startswith("--"):
                return None    # `-c`: its code is analyzed as a command of its own
            i += 2 if args[i] in ("-o", "+o", "-O", "+O") else 1
        if i < len(args) and args[i] == "--":
            i += 1
        if i >= len(args) or args[i] == "-":
            return "a shell script read from stdin", whole
        forms = _forms(args[i], cwd, env)
        if not (forms and all(_under(f, REPO) for f in forms)):
            return args[i], whole
        return None
    if cmd in ("source", "."):
        pos = _positionals(args)
        if pos and not all(_under(f, REPO) for f in _forms(pos[0], cwd, env)):
            return pos[0], "bash " + " ".join(shlex.quote(w) for w in args)
        return None
    if cmd in _INTERPS and not (len(args) == 1 and args[0] in _PY_INFO):
        return f"`{cmd}` code", whole
    if cmd in _AWKS and any(_AWK_IO.search(a) for a in args if not a.startswith("-")):
        return "an awk program that writes a file or runs a command", whole
    if cmd == "find" and _FIND_EXEC & set(args):
        return "`find -exec`", whole
    return None


# ----------------------------------------------------------------------------------- rules

_LEAK_RE = re.compile(
    r"getsource|getsourcelines|getfile|getmodule|__file__|__spec__|__loader__|__path__|\.origin\b"
    r"|get_source|get_data|read_text|read_bytes|\bopen\s*\(|linecache|shutil|copyfile|copytree"
    r"|importlib\.resources|pkgutil|co_code|\bdis\b|tokenize|\binspect\b|os\.walk|scandir|listdir"
    r"|\bglob\b|pathlib|Path\s*\("
)
_INTERP_CODE_FLAGS = {"python": ("-c",), "perl": ("-e", "-E"), "ruby": ("-e",), "node": ("-e", "-p", "--eval", "--print")}
_SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}

_ALL_PATH_WRITERS = {"rm", "rmdir", "unlink", "shred", "truncate", "touch", "mkdir", "chmod",
                     "chown", "chgrp", "chattr", "setfacl", "tee", "mkfifo", "mknod", "patch"}
_DEST_WRITERS = {"cp", "install", "ln", "rsync", "scp"}
_EDITORS = {"vi", "vim", "nvim", "view", "nano", "emacs", "ed", "ex", "code", "subl", "gedit",
            "micro", "joe", "pico", "kate"}
_GIT_GLOBAL_VAL = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path"}
_GIT_WRITE = {"commit", "push", "checkout", "reset", "stash", "restore", "switch", "clean",
              "merge", "rebase", "pull", "am", "apply", "cherry-pick", "revert", "rm", "mv",
              "add", "tag", "worktree", "init", "commit-tree", "update-ref", "update-index",
              "notes", "submodule", "gc", "prune", "filter-branch", "filter-repo", "replace",
              "fetch", "bisect", "sparse-checkout", "lfs"}
_GIT_CONTENT = {"show", "diff", "grep", "blame", "annotate", "cat-file", "archive",
                "format-patch", "whatchanged", "difftool", "bundle", "fast-export"}
_GIT_LOG_PATCH = re.compile(r"^(-p|-u|--patch.*|-L.*|-U\d*|--unified.*|--full-diff|-G.*|-S.*)$")


def _check_git(args: list, cwd: str, env: dict):
    i = 0
    while i < len(args) and args[i].startswith("-"):
        a = args[i]
        i += 2 if (a in _GIT_GLOBAL_VAL and "=" not in a) else 1
    if i >= len(args):
        return
    sub, rest = args[i], args[i + 1:]
    if sub in _GIT_WRITE:
        raise Deny(MSG_GIT.format(sub=sub))
    if sub == "branch" and _positionals(rest):
        raise Deny(MSG_GIT.format(sub="branch <name>"))
    if sub == "config" and not any(a in ("--get", "--get-all", "--list", "-l", "--get-regexp")
                                   for a in rest):
        raise Deny(MSG_GIT.format(sub="config"))
    content = sub in _GIT_CONTENT or (sub == "log" and any(_GIT_LOG_PATCH.match(a) for a in rest))
    if content:
        # Allowed only when every pathspec keeps away from the protected trees.
        if "--" in rest:
            specs = rest[rest.index("--") + 1:]
        else:
            specs = [a.split(":", 1)[1] for a in rest if ":" in a and not a.startswith("-")]
        if not specs or any(_is_ancestor_of_protected(s, cwd, env) for s in specs if s):
            raise Deny(MSG_GIT.format(sub=sub))


def _check_env_change(words: list):
    cmd = os.path.basename(words[0])
    args = words[1:]
    pos = _positionals(args)
    first = pos[0] if pos else ""
    if re.match(r"^pip[0-9.]*$", cmd) or cmd in ("easy_install", "pipx"):
        if first in ("install", "uninstall", "download", "wheel") or cmd == "easy_install":
            raise Deny(MSG_ENV)
    if _PY_RE.match(cmd):
        if "-m" in args:
            mod = args[args.index("-m") + 1] if args.index("-m") + 1 < len(args) else ""
            after = args[args.index("-m") + 2:]
            if mod in ("pip", "ensurepip", "easy_install") and (
                    mod != "pip" or (after and after[0] in ("install", "uninstall"))):
                raise Deny(MSG_ENV)
        if first.endswith("setup.py") and len(pos) > 1 and pos[1] in ("install", "develop"):
            raise Deny(MSG_ENV)
    if cmd == "uv" and (first in ("add", "remove", "sync") or
                        (first == "pip" and len(pos) > 1 and pos[1] in ("install", "uninstall", "sync"))):
        raise Deny(MSG_ENV)
    if cmd in ("conda", "mamba", "micromamba"):
        if first in ("install", "update", "upgrade", "remove", "uninstall", "create", "develop"):
            raise Deny(MSG_ENV)
        if first == "env" and len(pos) > 1 and pos[1] in ("create", "update", "remove", "config"):
            raise Deny(MSG_ENV)
    if cmd in ("apt", "apt-get", "dnf", "yum", "brew") and first in ("install", "remove", "purge",
                                                                     "upgrade", "update"):
        raise Deny(MSG_ENV)
    if cmd in ("npm", "pnpm", "yarn") and first in ("install", "i", "add", "uninstall", "remove") \
            and ("-g" in args or "--global" in args):
        raise Deny(MSG_ENV)


def _write_targets(cmd: str, args: list, cwd: str):
    """Paths a write command would create, change or remove; 'CWD' stands for the cwd."""
    if cmd in _ALL_PATH_WRITERS:
        tv = {"truncate": {"-s", "--size", "-r", "--reference"},
              "chmod": set(), "chown": set(), "mkdir": {"-m", "--mode"},
              "patch": {"-i", "--input", "-p", "-d", "--directory", "-o", "--output", "-r"}}.get(cmd, set())
        pos = _positionals(args, frozenset(tv))
        if cmd in ("chmod", "chown", "chgrp", "setfacl") and pos:
            pos = pos[1:]
        if cmd == "patch":
            return pos + [a for i, a in enumerate(args) if i and args[i - 1] in ("-o", "--output", "-d", "--directory")] + ["CWD"]
        return pos
    if cmd in _DEST_WRITERS:
        for i, a in enumerate(args):
            if a in ("-t", "--target-directory") and i + 1 < len(args):
                return [args[i + 1]]
            if a.startswith("--target-directory="):
                return [a.split("=", 1)[1]]
        pos = _positionals(args, frozenset({"-S", "--suffix", "-m", "--mode", "-o", "-g", "-e", "--rsh"}))
        return pos[-1:] if len(pos) >= 2 else ([] if cmd != "ln" else ["CWD"])
    if cmd == "mv":
        return _positionals(args, frozenset({"-t", "--target-directory", "-S", "--suffix"})) + \
            [args[i + 1] for i, a in enumerate(args[:-1]) if a in ("-t", "--target-directory")]
    if cmd in _EDITORS:
        return _positionals(args) or ["CWD"]
    if cmd == "sed" and any(a == "-i" or a.startswith("-i") or a.startswith("--in-place") or
                            (re.match(r"^-[a-zA-Z]*i", a) and not a.startswith("--")) for a in args):
        pos = _positionals(args, frozenset({"-e", "-f", "--expression", "--file", "-l"}))
        has_script_opt = any(a in ("-e", "-f") or a.startswith(("--expression", "--file")) for a in args)
        return pos if has_script_opt else pos[1:]
    if cmd in ("perl", "ruby") and any(re.match(r"^-[a-zA-Z]*i", a) for a in args):
        pos = _positionals(args, frozenset({"-e", "-E", "-I", "-M", "-m"}))
        return pos
    if cmd == "dd":
        return [a[3:] for a in args if a.startswith("of=")]
    if cmd == "curl":
        out = []
        for i, a in enumerate(args):
            if a in ("-o", "--output", "--output-dir") and i + 1 < len(args):
                out.append(args[i + 1])
            elif a.startswith("--output=") or a.startswith("--output-dir="):
                out.append(a.split("=", 1)[1])
            elif a in ("-O", "--remote-name", "--remote-name-all", "-J") or \
                    (re.match(r"^-[a-zA-Z]*O[a-zA-Z]*$", a)):
                out.append("CWD")
        return out
    if cmd == "wget":
        out, explicit = [], False
        for i, a in enumerate(args):
            if a in ("-O", "--output-document", "-P", "--directory-prefix") and i + 1 < len(args):
                if args[i + 1] != "-":
                    out.append(args[i + 1])
                explicit = True
            elif a.startswith(("--output-document=", "--directory-prefix=")):
                out.append(a.split("=", 1)[1])
                explicit = True
        return out if explicit else ["CWD"]
    if cmd == "tar":
        mode = args[0] if args else ""
        extract = ("x" in mode and not mode.startswith("--")) or "--extract" in args or "--get" in args \
            or any(re.match(r"^-[a-zA-Z]*x", a) for a in args)
        if extract:
            for i, a in enumerate(args):
                if a in ("-C", "--directory") and i + 1 < len(args):
                    return [args[i + 1]]
                if a.startswith("--directory="):
                    return [a.split("=", 1)[1]]
            return ["CWD"]
    if cmd == "unzip" and "-l" not in args and "-p" not in args:
        for i, a in enumerate(args):
            if a == "-d" and i + 1 < len(args):
                return [args[i + 1]]
        return ["CWD"]
    if cmd == "git" and "clone" in args:
        pos = _positionals(args[args.index("clone") + 1:], frozenset({"-b", "--branch", "--depth", "-o", "--origin"}))
        return [pos[1]] if len(pos) >= 2 else ["CWD"]
    return []


def _check_recursive_read(cmd: str, args: list, cwd: str, env: dict, piped_to_xargs: bool):
    roots = None
    if cmd in ("grep", "egrep", "fgrep"):
        rec = any(a in ("-r", "-R", "--recursive", "--dereference-recursive") or
                  (re.match(r"^-[a-zA-Z]+$", a) and ("r" in a or "R" in a)) or
                  a in ("--directories=recurse", "-drecurse") for a in args) or \
            ("-d" in args and args.index("-d") + 1 < len(args) and args[args.index("-d") + 1] == "recurse")
        if rec:
            pos = _positionals(args, frozenset({"-e", "-f", "-m", "-A", "-B", "-C", "-d", "-D",
                                                 "--include", "--exclude", "--exclude-dir"}))
            has_e = any(a in ("-e", "-f") or a.startswith(("--regexp", "--file")) for a in args)
            roots = (pos if has_e else pos[1:]) or ["."]
    elif cmd in ("rg", "ag", "ack", "ack-grep", "ripgrep"):
        pos = _positionals(args, frozenset({"-e", "-f", "-g", "--glob", "-t", "--type", "-T",
                                             "-m", "-A", "-B", "-C", "--max-depth", "-j", "--iglob"}))
        has_e = any(a in ("-e", "-f") or a.startswith(("--regexp", "--file")) for a in args)
        if "--files" in args:
            has_e = True
        roots = (pos if has_e else pos[1:]) or ["."]
    elif cmd == "find":
        r = []
        for a in args:
            if a.startswith(("-", "(", "!")) or a in ("(", "!"):
                break
            r.append(a)
        acts = {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls"}
        if piped_to_xargs or any(a in acts for a in args):
            roots = r or ["."]
            if "-delete" in args and any(_overlaps_repo(x, cwd, env) for x in roots):
                raise Deny(MSG_WRITE.format(where="find -delete"))
    elif cmd in ("tar", "zip", "7z", "7za", "rsync", "cp", "scp", "cpio", "pax"):
        recursive = cmd in ("tar", "zip", "7z", "7za", "cpio", "pax") or any(
            a in ("-r", "-R", "-a", "--recursive", "--archive") or
            (re.match(r"^-[a-zA-Z]+$", a) and any(c in a for c in "rRa")) for a in args)
        if recursive:
            pos = _positionals(args, frozenset({"-f", "-C", "--directory", "-t", "--target-directory", "-e"}))
            roots = pos
    if roots and any(_is_ancestor_of_protected(x, cwd, env) for x in roots):
        raise Deny(MSG_READ)


_JOINED_OPS = ("&&", "|&", ">&", "<&", "&>")    # `&` inside these does not start a job
_DETACH_WRAPPERS = {"nohup", "setsid"}
_DETACH_CMDS = {"disown", "systemd-run", "at", "batch", "daemonize"}


def _unjoined_job(tokens: list) -> bool:
    """True if the command starts a background job (`&`) with no `wait` after the last one."""
    last = None
    for i, t in enumerate(tokens):
        if _is_op(t):
            rest = t
            for op in _JOINED_OPS:
                rest = rest.replace(op, "")
            if "&" in rest:
                last = i
    if last is None:
        return False
    return not any(tokens[j] == "wait" and _is_op(tokens[j - 1]) for j in range(last + 1, len(tokens)))


def _detacher(raw: list, words: list):
    """The word that makes this simple command outlive the call, else None (rule F)."""
    for w in raw[:len(raw) - len(words)]:
        if os.path.basename(w) in _DETACH_WRAPPERS:
            return os.path.basename(w)
    cmd = os.path.basename(words[0]) if words else ""
    if cmd in _DETACH_CMDS:
        return cmd
    if cmd in ("tmux", "screen") and any(re.match(r"^-[A-Za-z]*d", a) for a in words[1:]):
        return f"a detached {cmd}"
    return None


def _names_record(text: str):
    m = _RECORD_RE.search(text or "")
    return m.group(1) if m else None


def _code_names_record(src: str):
    """A lighting record named in a string literal of `src`; docstrings and comments do not count.
    Code that does not parse as Python (a shell script) is read line by line without comments."""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return _names_record("\n".join(l.split("#", 1)[0] for l in src.splitlines()))
    docs = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        for stmt in body if isinstance(body, list) else []:
            if (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)):
                docs.add(id(stmt.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            hit = _names_record(node.value)
            if hit:
                return hit
    return None


_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
_CODE_BYTES = 2 << 20


def _read_code(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read(_CODE_BYTES)
    except OSError:
        return ""


def _check_record_code(words: list, cwd: str, env: dict) -> None:
    """Rule D, lighting records: the command after the shim names no record — not as an argument,
    not in a string literal of the script it runs or of a .py sibling that script imports, not in
    inline `-c` code."""
    rest = words[1:] if words and words[0] == "--" else words
    roots = _writable_roots(env)
    for k, w in enumerate(rest):
        expanded = _expand(w, env)
        hit = _names_record(expanded)
        if hit:
            raise Deny(MSG_RECORD.format(what=f"`{w}`", name=hit))
        if k and rest[k - 1] == "-c":
            hit = _code_names_record(w)
            if hit:
                raise Deny(MSG_RECORD.format(what="the inline code", name=hit))
            continue
        path = os.path.normpath(expanded if os.path.isabs(expanded) else os.path.join(cwd, expanded))
        if not os.path.isfile(path) or not any(_under(path, r) or _under(os.path.realpath(path), r)
                                               for r in roots):
            continue
        src = _read_code(path)
        hit = _code_names_record(src)
        if hit:
            raise Deny(MSG_RECORD.format(what=w, name=hit))
        folder = os.path.dirname(path)
        for mod in sorted(set(_IMPORT_RE.findall(src))):
            sib = os.path.join(folder, mod + ".py")
            if os.path.isfile(sib):
                hit = _code_names_record(_read_code(sib))
                if hit:
                    raise Deny(MSG_RECORD.format(what=f"{sib} (imported by {w})", name=hit))


def analyze(cmd: str, cwd: str, env: dict, depth: int = 0, agent: str = "planner",
            records: bool = False) -> None:
    """Raise Deny for a command the policy refuses. `records`: this agent's fork root holds the
    lighting records, so the code it runs behind the shim is read too (rule D)."""
    if depth > 4:
        raise Deny("Blocked: the command nests shells too deeply for the guard to read; run it directly.")
    if re.search(r"setup_(material_)?env\.sh", cmd):
        raise Deny(MSG_ENV)
    if "ARTISAN3D_SANDBOX" in cmd:
        raise Deny(MSG_SANDBOX)
    text, bodies = _strip_heredocs(cmd)
    for body, interp in bodies:
        for p in _pieces(body, env):
            if _is_protected(p, cwd, env):
                raise Deny(MSG_READ)
        if interp and re.search(r"\bartisan3d", body) and _LEAK_RE.search(body):
            raise Deny(MSG_READ)
        if records and interp:
            hit = _code_names_record(body)
            if hit:
                raise Deny(MSG_RECORD.format(what="the heredoc code", name=hit))
    try:
        tokens = _tokens(text)
    except ValueError as e:
        raise Deny(f"Blocked: the guard could not parse this command ({e}); simplify the quoting.")
    if _unjoined_job(tokens):
        raise Deny(MSG_DETACH.format(what="`&`"))
    segs = _segments(tokens)
    for k, seg in enumerate(segs):
        words, assigned, xargs = _unwrap(seg["words"], env)
        detach = _detacher(seg["words"], words)
        if detach:
            raise Deny(MSG_DETACH.format(what=f"`{detach}`" if " " not in detach else detach))
        nxt = segs[k + 1] if k + 1 < len(segs) else None
        piped_to_xargs = bool(nxt and seg["sep"] in ("|", "|&") and
                              any(os.path.basename(w) == "xargs" for w in nxt["words"][:4]))
        cmdname = os.path.basename(words[0]) if words else ""
        if cmdname == "sleep":
            raise Deny(MSG_SLEEP)
        args = words[1:]

        # Output redirections into the repository.
        for op, target in seg["redirs"]:
            if not target:
                continue
            if op in (">&", "<&", "&>") and re.match(r"^(\d+|-)$", target):
                continue
            if op.startswith("<<"):
                if op == "<<<":
                    if any(_is_protected(p, cwd, env) for p in _pieces(target, env)):
                        raise Deny(MSG_READ)
                continue
            if ">" in op and _in_repo(target, cwd, env):
                raise Deny(MSG_WRITE.format(where=f"redirection to {target}"))
            if ">" in op and _in_run(target, cwd, env) and not _expand(target, env).endswith(".py"):
                raise Deny(MSG_RUN_WRITE.format(cmd=op, target=target))
            if ">" in op and _is_room_src(target, cwd, env):
                raise Deny(MSG_ROOM_SRC.format(cmd=op, target=target))
            if any(_is_protected(p, cwd, env) for p in _pieces(target, env)):
                raise Deny(MSG_READ)

        if not words:
            continue

        # Nested shells: analyze their code as a command of its own.
        nested_idx = _shell_code_index(words) if cmdname in _SHELLS else None
        if nested_idx is not None:
            analyze(words[nested_idx], cwd, dict(env), depth + 1, agent, records)
        elif cmdname == "eval":
            analyze(" ".join(args), cwd, dict(env), depth + 1, agent, records)
            continue

        _check_env_change(words)

        # Python the agent wrote runs only as the shim's command (the shim is a tool, so the
        # script after its `--` is never this segment's script).
        script = _outside_script(words, cwd, env)
        if script is not None:
            raise Deny(MSG_FORK.format(script=script))
        code = _unsandboxed_code(words, cwd, env)
        if code is not None:
            raise Deny(MSG_CODE.format(what=code[0], example=code[1]))

        # Mentions of the protected trees. An environment NAME (`-n artisan3d`) is not a path.
        tool_idx = _tool_script_index(words, cwd, env)
        if tool_idx is not None:
            sp = _expand(words[tool_idx], env)
            _check_tool(sp if os.path.isabs(sp) else os.path.join(cwd, sp), words[tool_idx + 1:], agent)
            if records and sp.replace("\\", "/").endswith(SHIM):
                _check_record_code(words[tool_idx + 1:], cwd, env)
        runs_repo_code = tool_idx is not None or (
            _PY_RE.match(cmdname) and "-m" in args and args.index("-m") + 1 < len(args)
            and args[args.index("-m") + 1].split(".")[0] == "artisan3d")
        if runs_repo_code:
            # The tools write under $OUTPUT_DIR, whose default is the repo's precious outputs/.
            out = env.get("OUTPUT_DIR", "")
            if not out or _in_repo(out, cwd, env):
                raise Deny(MSG_WRITE.format(
                    where=f"OUTPUT_DIR is {'unset' if not out else out}, so the tool would write "
                          "inside the repo") + " Set OUTPUT_DIR to the run's directory under the run root.")
        env_name_idx = {i + 1 for i, w in enumerate(words)
                        if cmdname in ("conda", "mamba", "micromamba") and w in ("-n", "--name")}
        scan = [(i, w) for i, w in enumerate(words)
                if i != tool_idx and i != nested_idx and i not in env_name_idx]
        for _, w in scan:
            if any(_is_protected(p, cwd, env) for p in _pieces(w, env)):
                raise Deny(MSG_READ)
        for v in assigned:
            if any(_is_protected(p, cwd, env) for p in _pieces(v, env)):
                raise Deny(MSG_READ)

        # Inline interpreter code that reaches for library source without naming a path.
        base = re.sub(r"[0-9.]+$", "", cmdname)
        for flag in _INTERP_CODE_FLAGS.get(base, ()):
            if flag in args:
                j = args.index(flag) + 1
                code = args[j] if j < len(args) else ""
                if re.search(r"\bartisan3d", code) and _LEAK_RE.search(code):
                    raise Deny(MSG_READ)

        if cmdname == "git":
            _check_git(args, cwd, env)
        _check_recursive_read(cmdname, args, cwd, env, piped_to_xargs)

        # Writes into the repository.
        targets = _write_targets(cmdname, args, cwd)
        for t in targets:
            if t == "CWD":
                if _under(os.path.realpath(cwd), REPO) or _under(cwd, REPO):
                    raise Deny(MSG_WRITE.format(where=f"`{cmdname}` in the current directory {cwd}"))
            elif _in_repo(t, cwd, env):
                raise Deny(MSG_WRITE.format(where=f"`{cmdname}` on {t}"))
        _check_run_writes(cmdname, args, targets, cwd, env)
        if xargs and (cmdname in _ALL_PATH_WRITERS | _DEST_WRITERS | _EDITORS | {"mv", "sed", "perl"}):
            if _under(cwd, REPO) or any(_in_repo(p, cwd, env) for t in tokens if not _is_op(t)
                                        for p in _pieces(t, env) if "/" in p):
                raise Deny(MSG_WRITE.format(where=f"xargs {cmdname}"))

        # cd / pushd move the cwd for the segments after them.
        if cmdname in ("cd", "pushd"):
            pos = _positionals(args)
            dest = _expand(pos[0], env) if pos else os.path.expanduser("~")
            if dest != "-":
                dest = os.path.expanduser(dest)
                cwd = os.path.normpath(dest if os.path.isabs(dest) else os.path.join(cwd, dest))


_SHIM_RE = re.compile(r"((?:\S*/)?python[\d.]*\s+(?:-[A-Za-z]+\s+)*)(" + re.escape(SHIM) + r"\s+--\s)")


def fork_roots(agent: str, data: dict, out: str) -> list:
    """A fork writes anywhere under the run (one agent per stage, nothing in flight beside it)."""
    return []


def narrow_shim(command: str, roots: list) -> str:
    """The command with the shim call told this agent's roots (rule N), or unchanged."""
    if not roots or not _SHIM_RE.search(command):
        return command
    for r in roots:
        os.makedirs(r, exist_ok=True)      # Landlock grants only a dir that exists
    prefix = ("env ARTISAN3D_SANDBOX_NO_OUTPUT_ROOT=1 ARTISAN3D_SANDBOX_WRITABLE="
              + shlex.quote(os.pathsep.join(roots)) + " ")
    return _SHIM_RE.sub(lambda m: prefix + m.group(1) + m.group(2), command, count=1)


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except Exception as e:  # malformed input: fail closed
        print(f"Blocked: the Bash guard could not read its input ({e}).", file=sys.stderr)
        return 2
    if data.get("tool_name") != "Bash":
        return 0
    command = (data.get("tool_input") or {}).get("command") or ""
    cwd = data.get("cwd") or os.getcwd()
    agent = agent_of(data)
    try:
        out = os.environ.get("OUTPUT_DIR", "")
        roots = fork_roots(agent, data, out) if out else []
        analyze(command, cwd, dict(os.environ), agent=agent)
        narrowed = narrow_shim(command, roots)
    except Deny as d:
        print(str(d), file=sys.stderr)
        return 2
    except Exception as e:  # a guard bug blocks rather than lets a command through
        print(f"Blocked: the Bash guard failed on this command ({type(e).__name__}: {e}); "
              "rewrite it in a simpler form.", file=sys.stderr)
        return 2
    if narrowed != command:
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse", "permissionDecision": "allow",
            "updatedInput": {**(data.get("tool_input") or {}), "command": narrowed}}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
