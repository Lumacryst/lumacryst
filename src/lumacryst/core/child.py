"""Starting a second process of LumaCryst's own code.

A few jobs run in a process of their own: a path-traced render (a renderer crash
must not take the window with it), the graphics probe, a long symmetry search. In an
ordinary install that is ``python -m some.module``.

**In a packaged app there is no ``python``.** The installers (Briefcase) ship a small
launcher that embeds the interpreter and always runs the application, so
``sys.executable`` is the application itself: ``sys.executable -m module`` opened a
second window and reported "File not found: module" (the first users' report of Path
Trace, 9 Dec 2026). There the child is the launcher with ``--lumacryst-child module``,
which :func:`dispatch` turns into running that module, before anything graphical is
imported.

A child must not rely on its standard input and output either: a windowed launcher
on Windows may have none. Callers pass file paths instead.
"""

from __future__ import annotations

import contextlib
import json
import os
import runpy
import sys

#: The launcher argument that means "run this module instead of opening the window".
CHILD_FLAG = "--lumacryst-child"

#: Modules other than our own that the launcher may be asked to run: the add-on
#: installer, and the model downloader of an add-on (see ``core.addons``).
ALLOWED = frozenset({"pip", "ilmlip.pretrained"})

#: A JSON list to use as the launcher. Tests set it to ``[python, "-m", "lumacryst"]``
#: so the packaged route is exercised without building an installer.
COMMAND_ENV = "LUMACRYST_CHILD_COMMAND"


def packaged() -> bool:
    """Whether this is a packaged app, whose executable is not a Python interpreter."""
    name = (sys.executable or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return not name.startswith(("python", "pypy"))


def launcher() -> list[str] | None:
    """The command that starts the app's launcher, or None with a real interpreter."""
    override = os.environ.get(COMMAND_ENV)
    if override:
        return [str(part) for part in json.loads(override)]
    if packaged():
        return [own_program()]
    return None


#: The launcher's own path, handed from a launcher to the helpers it starts.
LAUNCHER_ENV = "LUMACRYST_LAUNCHER"
#: ``sys.argv[0]`` as it was when this module was first imported: the program, before
#: :func:`dispatch` puts a module's name there.
_ARGV0 = sys.argv[0] if sys.argv else ""


def own_program() -> str:
    """The path of the program that is running, to start it again as a helper.

    In a packaged app ``sys.executable`` can be empty (it is in the Linux packages),
    and ``sys.argv[0]`` only names the program until :func:`dispatch` runs a module,
    which replaces it with that module's file. A helper that started a helper of its
    own (the add-on installer running pip) therefore tried to execute
    ``addon_install.py`` and failed with "Permission denied"; every add-on install
    in the 11 Dec build ended that way. So: what the parent passed on, else what the
    operating system says this process is, else the first ``argv[0]`` seen.
    """
    handed = os.environ.get(LAUNCHER_ENV)
    if handed:
        return handed
    if sys.executable:
        return sys.executable
    try:
        return os.readlink("/proc/self/exe")  # Linux: the program itself, whatever argv says
    except OSError:
        pass
    import shutil

    return shutil.which(_ARGV0) or os.path.abspath(_ARGV0)


def command(module: str, *args: str) -> list[str]:
    """The command line that runs ``module`` as ``__main__`` in a new process."""
    start = launcher()
    if start is not None:
        return [*start, CHILD_FLAG, module, *args]
    return [sys.executable, "-m", module, *args]


#: Set for pip and everything it starts: the launcher then answers to the command
#: lines pip uses for a Python interpreter (see :func:`_as_python`).
AS_PYTHON_ENV = "LUMACRYST_AS_PYTHON"

#: The add-on installer's log file, for the launcher standing in for Python: what it
#: prints can be lost (a windowed launcher has no console), and pip then says only that
#: a build "exited with 1".
LOG_ENV = "LUMACRYST_ADDON_LOG"

_FLAGS_ALONE = frozenset({"-I", "-E", "-s", "-S", "-u", "-B", "-O", "-OO", "-q", "-P"})
_FLAGS_WITH_VALUE = frozenset({"-W", "-X"})


def _exit_code(error: SystemExit) -> int:
    return int(error.code) if isinstance(error.code, int) else (0 if error.code is None else 1)


def _holds_compiled_modules(folder: str) -> bool:
    from importlib import machinery

    try:
        return any(name.endswith(tuple(machinery.EXTENSION_SUFFIXES))
                   for name in os.listdir(folder))  # fmt: skip
    except OSError:
        return False


def _keep_the_standard_library(before: list[str]) -> None:
    """Put back the folders pip's build environment took off ``sys.path`` that hold
    the standard library's compiled modules.

    pip hides the interpreter's "site" folders from a build so that only the build's
    own requirements are seen. On Windows the first of those is the installation
    folder itself, and in the installed app that is where ``_socket.pyd`` and its
    like are: with it gone, setuptools could not be imported ("No module named
    '_socket'") and python-hostlist, which MACE needs, could not be prepared. They
    go back at the end of the path, after the build's own folders."""
    for folder in before:
        if folder and folder not in sys.path and _holds_compiled_modules(folder):
            sys.path.append(folder)


def _tell_the_log(argv: list[str]) -> None:
    """Add the exception being handled to the add-on installer's log."""
    import traceback

    log = os.environ.get(LOG_ENV)
    if log:
        with contextlib.suppress(OSError), open(log, "a", encoding="utf-8") as handle:
            handle.write(f"LumaCryst: a step of the build failed: {argv[1:]}\n")
            handle.write(traceback.format_exc() + "\n")


def _as_python(argv: list[str]) -> int:
    """Run ``argv`` the way ``python`` would: ``script.py args``, ``-m module args``
    or ``-c code args``.

    A few packages are published only as source (python-hostlist, which MACE needs;
    nvidia-ml-py3 for CHGNet). pip prepares those by starting "the interpreter" a few
    times, with a script of its own. A packaged app has no interpreter to start, so
    those installs failed ("Permission denied: ''"). While pip runs, the launcher
    stands in for one: only then, only for a process that inherited
    :data:`AS_PYTHON_ENV` from the installer, and it never opens a window. It cannot
    compile C; a package that needs that still fails, with the compiler's message."""
    args = list(argv[1:])
    isolated = False
    while args and args[0].startswith("-") and args[0] not in ("-m", "-c"):
        flag = args.pop(0)
        if flag in _FLAGS_WITH_VALUE:
            if args:
                args.pop(0)
        elif flag[:2] in _FLAGS_WITH_VALUE or flag in _FLAGS_ALONE:
            isolated = isolated or flag in ("-I", "-E")
        else:
            return 2
    if not args:
        return 2
    sys.executable = own_program()
    if not isolated:
        extra = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        sys.path[:0] = [p for p in extra if p not in sys.path]
        if extra and "sitecustomize" not in sys.modules:
            # pip's build environment is switched on by one of these
            before = list(sys.path)
            with contextlib.suppress(ImportError):
                import sitecustomize  # noqa: F401
            _keep_the_standard_library(before)
    try:
        if args[0] == "-m" and len(args) > 1:
            sys.argv = args[1:]
            runpy.run_module(args[1], run_name="__main__", alter_sys=True)
        elif args[0] == "-c" and len(args) > 1:
            sys.argv = ["-c", *args[2:]]
            exec(compile(args[1], "<string>", "exec"), {"__name__": "__main__"})
        elif args[0] in ("-m", "-c"):
            return 2
        else:
            sys.argv = args
            if not isolated:
                sys.path.insert(0, os.path.dirname(os.path.abspath(args[0])))
            runpy.run_path(args[0], run_name="__main__")
    except SystemExit as e:
        if _exit_code(e) != 0:
            _tell_the_log(argv)
        return _exit_code(e)
    except Exception:
        _tell_the_log(argv)
        raise
    return 0


def dispatch(argv: list[str]) -> int | None:
    """Run the module a parent asked for, if ``argv`` asks for one.

    Returns None when this is an ordinary start (open the window), otherwise the exit
    code after the module has run. Called first thing by the application's entry
    point, so a child never imports Qt or opens a window."""
    if CHILD_FLAG not in argv:
        if os.environ.get(AS_PYTHON_ENV) and packaged():
            return _as_python(argv)
        return None
    at = argv.index(CHILD_FLAG)
    if at + 1 >= len(argv):
        return 2
    module = argv[at + 1]
    if not module.startswith("lumacryst.") and module not in ALLOWED:
        return 2  # only our own modules and what the add-on installer needs
    # before argv is changed below: the helper may need to start helpers of its own
    os.environ.setdefault(LAUNCHER_ENV, own_program())
    if module == "pip" and packaged():
        # pip starts "python" to prepare a package published as source
        os.environ[AS_PYTHON_ENV] = "1"
        sys.executable = own_program()
    sys.argv = [module, *argv[at + 2 :]]
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    except SystemExit as e:
        return _exit_code(e)
    return 0


def ensure_streams() -> None:
    """Give the process somewhere to print when it has no console.

    A windowed program on Windows starts with ``sys.stdout`` and ``sys.stderr`` set
    to None. Libraries that draw a progress bar (tqdm, inside pymatgen's OPTIMADE
    client) then fail on the first write; pymatgen takes that for a provider that
    did not answer, and every OPTIMADE search on Windows came back empty."""
    import os

    for name in ("stdout", "stderr"):
        if getattr(sys, name, None) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115
