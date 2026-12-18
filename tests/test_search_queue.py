#!/usr/bin/env python3
"""experiments/v3_search/benchmark_backbones.ps1 (WP26; project doc "WP27
config decisions", "Running WP26"): the queue carries on past a failure and
never hides one. The real script is run by PowerShell in a small repository of its
own, with a stand-in for run.py that does what a plan says: succeed, refuse,
crash, be killed, end cleanly with nothing done, fail its checks, or crash
after closing. Nothing is scored.

    python tests/test_search_queue.py
"""
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evaluate import search as S  # noqa: E402
from evaluate import text_step as X  # noqa: E402
from splits.spec import load_yaml_strict  # noqa: E402

HERE = os.path.join(ROOT, "experiments", "v3_search")
SHELL = shutil.which("powershell") or shutil.which("pwsh")
FAILS, COUNT = [], [0]
GPU0 = ["bioclip25_huge", "clip_laion2b", "bioclip2", "bio_dino_252"]
GPU1 = ["dinov3_vith16plus", "siglip2_naflex", "dinov3_vitl16",
        "dinov2_vitl14_reg"]
TEXT = {"clip_laion2b", "bioclip2", "bioclip25_huge", "siglip2_naflex"}

STUB = '''import argparse, json, os, sys, time
ap = argparse.ArgumentParser()
what = ap.add_mutually_exclusive_group(required=True)
for s in ("step1", "step2", "search", "text"):
    what.add_argument("--" + s, action="store_true")
ap.add_argument("--backbone")
ap.add_argument("--device")
a = ap.parse_args()
step = [s for s in ("step1", "step2", "search", "text") if getattr(a, s)][0]
P = json.load(open(os.path.join(os.environ["QUEUE_PLAN"], "plan.json")))
calls = os.path.join(os.environ["QUEUE_PLAN"], "calls.txt")
me = f"{a.backbone} {step}"
before = open(calls).read().splitlines() if os.path.exists(calls) else []
with open(calls, "a") as fh:
    fh.write(f"{me} {a.device}\\n")
n = sum(x.startswith(me + " ") for x in before)
does = P["do"].get(me, [])
does = does[n] if n < len(does) else "ok"
out = os.path.join(P["text" if step == "text" else "out"], a.backbone)
passed, failed = P["names"]["text" if step == "text" else "search"]
passed, failed = os.path.join(out, passed), os.path.join(out, failed)
def put(p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w").write("{}")
print(f"working: {me}, call {n}")
if os.path.exists(failed):
    sys.exit("NOT SCORED: its checks failed; examine")
if step in ("search", "text") and os.path.exists(passed):
    sys.exit("NOT SCORED: complete")
if does == "refuse":
    sys.exit("\\nNOT SCORED: a refusal")
if does == "crash":
    put(os.path.join(out, "trials", "00000_x.json"))
    raise RuntimeError("first line\\n\\nlast line of the message")
if does == "killed":
    os._exit(77)
if does == "nothing":
    sys.exit(0)
if does == "checks":
    put(failed)
    sys.exit("MANIFEST CHECKS FAILED")
if does == "both":
    put(passed)
    put(failed)
    sys.exit(0)
if does == "slow":
    put(os.path.join(out, "trials", "00000_x.json"))
    open(os.path.join(os.environ["QUEUE_PLAN"], "slow"), "w").close()
    time.sleep(600)
put(os.path.join(out, "trials", f"{n:05d}_{step}.json"))
if step in ("search", "text"):
    put(passed)
if does == "late":
    raise RuntimeError("after closing")
print("finished " + me)
'''


def check(name, ok, detail=""):
    COUNT[0] += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (
        f"\n        {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def guarded(name, f):
    """A group that raises is a failed check, not the end of the tests."""
    t = time.time()
    print(name)
    try:
        f()
    except Exception as e:                                   # noqa: BLE001
        check(f"{name}: no exception", False, f"{type(e).__name__}: {e}")
    print(f"     ({name}: {time.time() - t:.0f} s)")


def git(root, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-c",
         "commit.gpgsign=false", "-c", "core.autocrlf=false", *args],
        cwd=root, check=True, capture_output=True, text=True).stdout.strip()


class Box:
    """A repository: the real script and the stand-in run.py."""

    def __init__(self, tmp, do=None):
        self.dir = tempfile.mkdtemp(dir=tmp)
        self.root = os.path.join(self.dir, "repo")
        at = os.path.join(self.root, "experiments", "v3_search")
        os.makedirs(at)
        shutil.copy(os.path.join(HERE, "benchmark_backbones.ps1"), at)
        self.results = os.path.join(self.dir, "results")
        self.out = os.path.join(self.results, "v3_search")
        self.text = os.path.join(self.results, "v3_search_text")
        self.notes = os.path.join(self.results, "v3_search_queue")
        with open(os.path.join(at, "run.yaml"), "w") as fh:
            fh.write("# out: not this\nspec: x\n"
                     f"out: {self.out.replace(os.sep, '/')}   # a comment\n"
                     f"out_text: {self.text.replace(os.sep, '/')}\n"
                     "device: cuda:0\n")
        with open(os.path.join(at, "run.py"), "w") as fh:
            fh.write(STUB)
        git(self.root, "init", "-q")
        git(self.root, "config", "core.autocrlf", "false")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-qm", "x")
        self.ps1 = os.path.join(at, "benchmark_backbones.ps1")
        self.plan(do or {})

    def plan(self, do):
        with open(os.path.join(self.dir, "plan.json"), "w") as fh:
            json.dump({"do": do, "out": self.out, "text": self.text,
                       "names": {
                           "search": [S.MANIFEST, S.FAILED],
                           "text": [X.MANIFEST, X.FAILED]}}, fh)

    def command(self, *args):
        return [SHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy",
                "Bypass", "-File", self.ps1, *args]

    def env(self, **more):
        return {**os.environ, "QUEUE_PLAN": self.dir, **more}

    def run(self, *args, env=None):
        """-> (exit code, everything said)"""
        r = subprocess.run(self.command(*args), env=env or self.env(),
                           capture_output=True, text=True, timeout=600)
        return r.returncode, re.sub("\x1b\\[[0-9;]*m", "",
                                    r.stdout + r.stderr)

    def queue(self, gpu=0, **kw):
        return self.run("-Gpu", str(gpu), "-WaitSeconds", "0", **kw)

    def calls(self):
        """The commands run since last asked, in order."""
        p = os.path.join(self.dir, "calls.txt")
        if not os.path.exists(p):
            return []
        with open(p) as fh:
            got = fh.read().splitlines()
        new, self.seen = got[getattr(self, "seen", 0):], len(got)
        return new

    def ending(self, gpu=0):
        """What the last queue said last, from its log: the failed attempts,
        the states and the verdict."""
        log = self.note(f"gpu{gpu}.log")
        return [ln.strip() for ln in log[log.rindex("=== queue on GPU"):]
                .splitlines()[1:] if ln.strip()]

    def note(self, name):
        p = os.path.join(self.notes, name)
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8-sig") as fh:
            return fh.read()


def steps(backbones, gpu=0):
    """The commands of a queue where nothing fails."""
    return [f"{b} {s} cuda:{gpu}" for b in backbones
            for s in ["step1", "step2", "search"] + ["text"] * (b in TEXT)]


def has(said, *texts):
    """Every text in what was said, whatever the line breaks: Windows
    PowerShell may wrap a long line where it likes."""
    flat = re.sub(r"\s", "", said)
    return all(re.sub(r"\s", "", t) in flat for t in texts)


def last(said):
    return said.strip().splitlines()[-1].strip()


# ===================================================================
def test_lists(tmp):
    ext = load_yaml_strict(os.path.join(ROOT, "experiments", "v3_extract",
                                        "spec.yaml"))
    spec = load_yaml_strict(os.path.join(HERE, "spec.yaml"))
    names = ext["backbones"]
    names = {b["name"] if isinstance(b, dict) else b for b in names}
    check("the eight backbones of the extraction spec, each in one queue",
          sorted(GPU0 + GPU1) == sorted(names) and len(names) == 8,
          str(names))
    check("the search spec's text backbones",
          TEXT == set(spec["rules"]["text_backbones"]))


def test_all_well(tmp):
    for gpu, mine in ((0, GPU0), (1, GPU1)):
        b = Box(tmp)
        code, said = b.queue(gpu)
        check(f"GPU {gpu}: every command once, in order, on its own GPU; "
              "text last and only where there is text",
              b.calls() == steps(mine, gpu), str(said[-1500:]))
        check("... exit 0; the last words: its four, all done", code == 0
              and b.ending(gpu) == [f"DONE      {x}" for x in mine]
              + ["all 4 backbones done"]
              and last(said) == "all 4 backbones done", str(b.ending(gpu)))
        check("... no failure kept", b.note(f"failures_gpu{gpu}.txt") == "")
        log = b.note(f"gpu{gpu}.log")
        check("... the log holds what the commands printed", all(
            f"finished {b_} {s}" in log for b_, s in (
                x.split()[:2] for x in steps(mine))))
        code, said = b.run("-Status")
        check("... the status: the other queue's four not done, exit 1",
              code == 1 and said.count("  DONE") == 4
              and said.count("NOT DONE  ") == 4
              and last(said) == "4 of 8 backbones NOT DONE", said)
    other = Box(tmp)
    shutil.copytree(b.out, other.out)
    shutil.copytree(b.text, other.text)
    other.queue(0)
    code, said = other.run("-Status")
    check("the status when all eight are done: exit 0", code == 0
          and last(said) == "all 8 backbones done"
          and "NOT DONE" not in said, said)


def test_moves_on(tmp):
    b = Box(tmp, {"clip_laion2b search": ["crash"] * 9})
    code, said = b.queue()
    want = steps(GPU0)
    i = want.index("clip_laion2b search cuda:0")
    want[i:i + 2] = ["clip_laion2b search cuda:0"] * 5      # its text unrun
    check("one search that always crashes: tried five times, its text step "
          "left, the next backbones run", b.calls() == want)
    end = b.ending()
    check("... exit 1; the last words name it, after its five failed "
          "attempts", code == 1 and end[-1] == "1 of 4 backbones NOT DONE"
          and [x for x in end if x.startswith("NOT DONE")] == [
              "NOT DONE  clip_laion2b: its search is not finished: 3 "
              "records, last heard of 0 min ago"]
          and last(said) == "1 of 4 backbones NOT DONE"
          and [x for x in end if "attempt" in x][0]
          == "5 failed attempts, put right or not:"
          and len([x for x in end if "clip_laion2b --search, attempt" in x])
          == 5, str(end))
    kept = b.note("failures_gpu0.txt").splitlines()
    check("... the five kept, with their exit code", len(kept) == 5 and all(
        f"clip_laion2b --search, attempt {n}: exit code 1" in x
        for n, x in enumerate(kept, 1)), str(kept))
    log = b.note("gpu0.log")
    check("... the whole message in the log, its empty line too",
          log.count("RuntimeError: first line") == 5
          and len(re.findall(r"first line\r?\n\r?\nlast line of the message",
                             log)) == 5
          and "RemoteException" not in log, log[-3000:])
    code, said = b.run("-Status")
    check("the status says it too, with the five attempts", code == 1
          and has(said, "NOT DONE  clip_laion2b")
          and said.count("clip_laion2b --search, attempt") == 5
          and last(said) == "5 of 8 backbones NOT DONE", said)
    b.plan({})
    code, said = b.queue()
    check("the same line again: what is done passed over, the rest run",
          b.calls() == steps(["clip_laion2b"]) and code == 0
          and said.count(": already done") == 3, said)
    check("... the old failures still kept",
          b.note("failures_gpu0.txt").splitlines() == kept)
    code, said = b.run("-Status")
    check("... and still in the status, beside DONE",
          "DONE      clip_laion2b" in said
          and "NOT DONE  clip_laion2b" not in said
          and said.count("clip_laion2b --search, attempt") == 5, said)


def test_text(tmp):
    b = Box(tmp, {"bioclip2 text": ["crash"] * 5,
                  "clip_laion2b search": ["both"]})
    code, said = b.queue()
    want = steps(GPU0)
    want.remove("clip_laion2b text cuda:0")
    i = want.index("bioclip2 text cuda:0")
    want[i:i + 1] = ["bioclip2 text cuda:0"] * 5
    check("a text step that always crashes: the next backbone runs",
          b.calls() == want, said[-1500:])
    end = b.ending()
    check("... its search done, its text step named", code == 1
          and "NOT DONE  bioclip2: its text is not finished: 1 records, "
          "last heard of 0 min ago" in end, str(end))
    check("ended cleanly with a failed manifest beside a passed one: not "
          "done, not run again", any(x.startswith(
              "NOT DONE  clip_laion2b: its search CHECKS FAILED") for x in end)
          and end[-1] == "2 of 4 backbones NOT DONE", str(end))
    b.plan({})
    b.queue()
    check("the same line again: only the text step is left to run",
          b.calls() == ["bioclip2 text cuda:0"])


def test_put_right(tmp):
    b = Box(tmp, {"bioclip2 step2": ["killed", "refuse"],
                  "bio_dino_252 search": ["nothing"],
                  "bioclip25_huge text": ["late"]})
    code, said = b.queue()
    check("failures put right by a retry: all done, exit 0", code == 0
          and b.ending()[-1] == "all 4 backbones done", said[-1500:])
    end = b.ending()
    check("... and every one still said at the end",
          end[0] == "4 failed attempts, put right or not:" and [
              re.sub(r"^.*?  ", "", x) for x in end[1:5]] == [
              "bioclip25_huge --text, attempt 1: exit code 1",
              "bioclip2 --step2, attempt 1: exit code 77",
              "bioclip2 --step2, attempt 2: exit code 1",
              "bio_dino_252 --search, attempt 1: ended cleanly but left no "
              "passed manifest"], str(end))
    calls = b.calls()
    check("... the same command run again, nothing skipped",
          [x for x in calls if x.startswith(("bioclip2 ", "bio_dino"))]
          == ["bioclip2 step1 cuda:0"] + ["bioclip2 step2 cuda:0"] * 3
          + ["bioclip2 search cuda:0", "bioclip2 text cuda:0",
             "bio_dino_252 step1 cuda:0", "bio_dino_252 step2 cuda:0"]
          + ["bio_dino_252 search cuda:0"] * 2, str(calls))
    check("... one that had closed its folder is not run again",
          calls.count("bioclip25_huge text cuda:0") == 1)


def test_worst(tmp):
    b = Box(tmp, {"bioclip25_huge step1": ["refuse"] * 5,
                  "clip_laion2b search": ["checks"],
                  "bioclip2 text": ["checks"],
                  "bio_dino_252 search": ["nothing"] * 5})
    code, said = b.queue()
    check("all four fail: each in turn, none of them past its failure",
          b.calls() == ["bioclip25_huge step1 cuda:0"] * 5
          + steps(["clip_laion2b"])[:3] + steps(["bioclip2"])
          + steps(["bio_dino_252"]) + ["bio_dino_252 search cuda:0"] * 4)
    end = b.ending()
    check("... exit 1; all four named with what is missing; failed checks "
          "by their file", code == 1
          and end[-1] == "4 of 4 backbones NOT DONE"
          and "NOT DONE  bioclip25_huge: its search has no record yet" in end
          and "NOT DONE  clip_laion2b: its search CHECKS FAILED: examine "
          + os.path.join(b.out, "clip_laion2b", S.FAILED)
          in [x.replace("/", os.sep) for x in end]
          and "NOT DONE  bioclip2: its text CHECKS FAILED: examine "
          + os.path.join(b.text, "bioclip2", X.FAILED)
          in [x.replace("/", os.sep) for x in end]
          and any(x.startswith("NOT DONE  bio_dino_252: its search is not "
                               "finished: 2 records") for x in end), str(end))
    b.plan({})
    code, said = b.queue()
    check("the same line again: failed checks are never run again",
          b.calls() == steps(["bioclip25_huge", "bio_dino_252"])
          and code == 1 and b.ending()[-1] == "2 of 4 backbones NOT DONE",
          said[-1500:])
    with open(os.path.join(b.out, "bio_dino_252", S.FAILED),
              "w") as fh:
        fh.write("{}")
    code, said = b.run("-Status")
    check("a failed manifest beside a passed one: not done",
          has(said, "NOT DONE  bio_dino_252: its search CHECKS FAILED"), said)


def test_no_python(tmp):
    b = Box(tmp)
    only = os.path.join(b.dir, "bin")             # git, and no python
    os.makedirs(only)
    real = shutil.which("git")
    if os.name == "nt":
        path = os.path.dirname(real) + os.pathsep + os.path.join(
            os.environ["SystemRoot"], "System32")
    else:
        os.symlink(real, os.path.join(only, "git"))
        path = only
    code, said = b.queue(env=b.env(PATH=path))
    check("python not found: every attempt a failure, not the last "
          "command's success", code == 1 and b.calls() == []
          and [x.split("  ")[1] for x in b.note(
              "failures_gpu0.txt").splitlines()] == [
              f"{x} --step1, attempt {n}: exit code -1" for x in GPU0
              for n in range(1, 6)]
          and b.ending()[-1] == "4 of 4 backbones NOT DONE", said[-1500:])


def test_refusals(tmp):
    b = Box(tmp)
    with open(os.path.join(b.root, "new.txt"), "w") as fh:
        fh.write("x")
    code, said = b.queue()
    check("uncommitted changes: refused, nothing run or written",
          code == 1 and has(said, "uncommitted changes") and b.calls() == []
          and not os.path.exists(b.results), said)
    code, said = b.run("-Status")
    check("the status needs no clean tree, and writes nothing", code == 1
          and "8 of 8 backbones NOT DONE" in said
          and said.count("queue NOT running") == 2
          and not os.path.exists(b.results), said)
    for name, args in (("no argument", []), ("another GPU", ["-Gpu", "2"]),
                       ("both", ["-Gpu", "0", "-Status"])):
        code, said = b.run(*args)
        check(f"refused: {name}", code != 0 and b.calls() == [], said)
    b = Box(tmp)
    remove(os.path.join(b.root, ".git"))
    code, said = b.queue(env=b.env(GIT_CEILING_DIRECTORIES=tmp))
    check("not a repository: refused", code == 1 and b.calls() == [], said)


def remove(folder, quietly=False):
    """git's object files are read-only, which stops Windows deleting them."""
    for d, _, files in os.walk(folder):
        for f in files:
            os.chmod(os.path.join(d, f), 0o700)
    shutil.rmtree(folder, ignore_errors=quietly)


@contextlib.contextmanager
def started(b, gpu):
    """A queue left running, in a search that does not end."""
    p = subprocess.Popen(b.command("-Gpu", str(gpu), "-WaitSeconds", "0"),
                         env=b.env(), stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            if os.path.exists(os.path.join(b.dir, "slow")):
                break
            time.sleep(0.1)
        yield p
    finally:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)],
                           capture_output=True)
        else:
            subprocess.run(["pkill", "-9", "-P", str(p.pid)])
            p.kill()
        p.wait()


def test_running(tmp):
    b = Box(tmp, {"clip_laion2b search": ["slow"]})
    with started(b, 0):
        code, said = b.queue()
        check("a second queue on the same GPU: refused", code == 1
              and has(said, "already running on GPU 0"), said)
        code, said = b.run("-Status")
        check("the status while it runs: running, what is done, and the age "
              "of the last record", code == 1
              and "GPU 0: queue running" in said
              and "GPU 1: queue NOT running" in said
              and "  DONE      bioclip25_huge" in said
              and has(said, "clip_laion2b: its search is not finished: 3 "
                      "records, last heard of 0 min ago"), said)
        trials = os.path.join(b.out, "clip_laion2b", "trials")
        old = time.time() - 125 * 60 - 30
        for f in os.listdir(trials):
            os.utime(os.path.join(trials, f), (old, old))
        _, said = b.run("-Status")
        check("... a search that has gone quiet shows",
              has(said, "3 records, last heard of 125 min ago"), said)
        reruns = os.path.join(b.out, "clip_laion2b", "reruns")
        os.makedirs(reruns)
        with open(os.path.join(reruns, "00000_x.json"), "w") as fh:
            fh.write("{}")
        _, said = b.run("-Status")
        check("... its reruns count as news, not as records",
              has(said, "3 records, last heard of 0 min ago"), said)
    time.sleep(1)
    code, said = b.run("-Status")
    check("the queue killed outright: not running, the rest not done",
          "GPU 0: queue NOT running" in said
          and "7 of 8 backbones NOT DONE" in said, said)
    b.calls()
    b.plan({})
    code, said = b.queue()
    check("... and the same line finishes it", code == 0
          and b.calls() == steps(GPU0[1:]), said[-1500:])


def main():
    if SHELL is None:
        print("no PowerShell here: these tests need one")
        sys.exit(1)
    tmp = tempfile.mkdtemp(prefix="queue_")
    try:
        for name, f in (("1 the lists", test_lists),
                        ("2 nothing fails", test_all_well),
                        ("3 one fails", test_moves_on),
                        ("4 the text step fails", test_text),
                        ("5 put right by a retry", test_put_right),
                        ("6 all fail", test_worst),
                        ("7 no python", test_no_python),
                        ("8 refusals", test_refusals),
                        ("9 running, killed, finished", test_running)):
            guarded(name, lambda: f(tmp))
    finally:
        remove(tmp, quietly=True)
    print(f"\n{len(FAILS)} FAILED: {FAILS}" if FAILS else
          f"\nALL PASS ({COUNT[0]})")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
