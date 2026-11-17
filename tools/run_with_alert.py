"""Run a long job under a watchdog that reports on exit, writing everything into the run folder.

Author: Varun Chandra.

Adapted from audit/run_with_alert.py in the handoff-rl project. Two things changed, both so
that one wrapper can serve several runs out of one checked-in copy:

  * every artefact (log, markers, summary) goes to RUN_DIR, not to the directory holding this
    script. The original wrote into its own directory, so a second run would overwrite the
    first run's log and markers.
  * the wrapper only ever unlinks the DONE/FAILED markers it is about to rewrite, and asserts
    they resolve inside RUN_DIR first. Nothing outside RUN_DIR is removed.

The reporting contract is unchanged: the child is run as a subprocess, its combined output is
streamed to the log, and a marker is written on exit no matter how it exits -- clean, non-zero,
crash or Ctrl-C. The marker write is in a `finally`, so only SIGKILL loses it.

  RUN_DIR       (required) where the log, markers and SUMMARY.txt go
  CHILD_CMD     (required) the command to run
  WORK_DIR      cwd for the child (default: the repo root, two levels up from this file)
  RUN_LOG_NAME  log filename inside RUN_DIR (default run.log)
  TOTAL_EPOCHS  denominator for the progress line
  HEARTBEAT_SEC seconds between heartbeats (default 1800)
  WANDB_PROJECT wandb project for alerts (default genai-final-project)

  --no-wandb    markers + log only, no credential used
  --alert-test  send one alert and exit without running the child

PROGRESS. diffusion/train.py prints `epoch <n> step <s> loss <l> <t>s/step` every 10 epochs;
that is what the heartbeat parses. A child that prints `[PROGRESS] done=<k> total=<N>` is
preferred when present. If neither appears the heartbeat says so rather than inventing a number.
"""
import os, re, sys, time, signal, subprocess, threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

RUN_DIR = Path(os.environ["RUN_DIR"]).resolve() if os.environ.get("RUN_DIR") else None
if RUN_DIR is None:
    sys.exit("RUN_DIR is required: the wrapper will not write into its own directory.")
RUN_DIR.mkdir(parents=True, exist_ok=True)

RUN_LOG = RUN_DIR / os.environ.get("RUN_LOG_NAME", "run.log")
SUMMARY = RUN_DIR / "SUMMARY.txt"
DONE, FAILED = RUN_DIR / "DONE", RUN_DIR / "FAILED"
WORK_DIR = Path(os.environ.get("WORK_DIR", REPO)).resolve()
HEARTBEAT_SEC = int(os.environ.get("HEARTBEAT_SEC", "1800"))
TOTAL_FALLBACK = int(os.environ.get("TOTAL_EPOCHS", "0")) or None
CHILD_CMD = os.environ.get("CHILD_CMD")
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "genai-final-project")

PROGRESS_RE = re.compile(r"\[PROGRESS\]\s+done=(\d+)\s+total=(\d+)")
EPOCH_RE = re.compile(r"^epoch\s+(\d+)\s+step\s+\d+")
STAGE_RE = re.compile(r"^\[ALERT\]\s+([^|]{1,120})\|(.*)$")
MAX_STAGE_ALERTS = 12
TAIL_N = 60

_state = {"done": 0, "total": None, "src": "none"}
_lock = threading.Lock()


def guard(p: Path) -> Path:
    """Refuse to touch anything that is not inside RUN_DIR."""
    p = p.resolve()
    if RUN_DIR not in p.parents and p != RUN_DIR:
        raise RuntimeError(f"refusing to touch {p}: outside RUN_DIR {RUN_DIR}")
    return p


def tail(path, n=TAIL_N):
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except Exception as e:
        return f"(could not read {path}: {e})"
    return "\n".join(lines[-n:]) if lines else f"({path} is empty)"


def hms(sec):
    sec = int(sec)
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m{sec % 60:02d}s"


def progress_str():
    with _lock:
        d, t, src = _state["done"], _state["total"] or TOTAL_FALLBACK, _state["src"]
    if src == "none":
        return "no progress lines seen yet", 0, t
    return f"{d}/{t if t else '?'} epochs ({src})", d, t


class _NoWandb:
    AlertLevel = type("L", (), {"INFO": "INFO", "ERROR": "ERROR"})

    @staticmethod
    def alert(title, text, level="INFO"):
        print(f"[ALERT/{level}] {title}\n{text}", flush=True)

    def log(self, *a, **k):
        pass

    def finish(self):
        pass


def main():
    no_wandb = "--no-wandb" in sys.argv
    alert_test = "--alert-test" in sys.argv
    if not CHILD_CMD and not alert_test:
        sys.exit("CHILD_CMD is required.")

    wandb = run = _NoWandb()
    if not no_wandb:
        try:
            import wandb as _w
            if not _w.api.api_key:
                raise RuntimeError("no api key resolved")
            run = _w.init(project=WANDB_PROJECT, name=RUN_DIR.name,
                          job_type="train", settings=_w.Settings(console="off"),
                          config=dict(child_cmd=CHILD_CMD, run_dir=str(RUN_DIR),
                                      total_epochs=TOTAL_FALLBACK))
            wandb = _w
        except Exception as e:
            # Never block a long run on the notification channel.
            print(f"[ALERT] wandb unavailable ({e}); falling back to markers + log only.",
                  file=sys.stderr, flush=True)
            wandb = run = _NoWandb()

    try:
        if alert_test:
            wandb.alert(title="alert test",
                        text=f"host {os.uname().nodename}\nrun dir {RUN_DIR}\n"
                             f"child would be: {CHILD_CMD}\nNo training was run.",
                        level=wandb.AlertLevel.INFO)
            print("[ALERT] sent 'alert test'. Nothing was run.")
            return 0

        wandb.alert(title=f"{RUN_DIR.name} started",
                    text=f"host {os.uname().nodename}\ncmd  {CHILD_CMD}\n"
                         f"cwd  {WORK_DIR}\nrun dir {RUN_DIR}\n"
                         f"expecting ~{TOTAL_FALLBACK} epochs",
                    level=wandb.AlertLevel.INFO)

        for m in (DONE, FAILED):
            guard(m).unlink(missing_ok=True)
        t0 = time.time()
        rc, err = None, None
        stop = threading.Event()

        def heartbeat():
            while not stop.wait(HEARTBEAT_SEC):
                msg, d, t = progress_str()
                run.log({"epochs_done": d, "epochs_total": t or 0,
                         "elapsed_sec": time.time() - t0})
                print(f"[HEARTBEAT] {msg}, elapsed {hms(time.time() - t0)}", flush=True)

        sent = {"n": 0}

        def stage_alert(title, text):
            if sent["n"] >= MAX_STAGE_ALERTS:
                return
            sent["n"] += 1
            try:
                wandb.alert(title=title.strip()[:120],
                            text=text.replace("\\n", "\n").strip()[:4000],
                            level=wandb.AlertLevel.INFO)
            except Exception as e:
                print(f"[ALERT] stage alert failed: {e}", file=sys.stderr)

        hb = threading.Thread(target=heartbeat, daemon=True)
        hb.start()
        proc = None
        try:
            with open(guard(RUN_LOG), "w", buffering=1) as log:
                log.write(f"# started {time.strftime('%Y-%m-%d %H:%M:%S %Z')}\n")
                log.write(f"# cmd: {CHILD_CMD}\n# cwd: {WORK_DIR}\n")
                proc = subprocess.Popen(CHILD_CMD, shell=True, cwd=str(WORK_DIR),
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, bufsize=1, start_new_session=True)
                for line in proc.stdout:
                    log.write(line)
                    sys.stdout.write(line)
                    sm = STAGE_RE.match(line.rstrip())
                    if sm:
                        stage_alert(sm.group(1), sm.group(2))
                    m = PROGRESS_RE.search(line)
                    em = EPOCH_RE.match(line)
                    with _lock:
                        if m:
                            _state["done"] = int(m.group(1))
                            _state["total"] = int(m.group(2))
                            _state["src"] = "child [PROGRESS]"
                        elif em and _state["src"] != "child [PROGRESS]":
                            _state["done"] = int(em.group(1))
                            _state["src"] = "train.py epoch lines"
                rc = proc.wait()
        except BaseException as e:
            err = f"{type(e).__name__}: {e}"
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=60)
                except Exception:
                    pass
                rc = proc.poll()
            raise
        finally:
            stop.set()
            wall = time.time() - t0
            msg, d, t = progress_str()
            ok = (rc == 0) and err is None
            body = SUMMARY if SUMMARY.exists() else RUN_LOG
            text = (f"exit code: {rc}\nwall time: {hms(wall)}\nprogress: {msg}\n"
                    + (f"exception: {err}\n" if err else "")
                    + f"\n--- last {TAIL_N} lines of {body.name} ---\n{tail(body)}")
            guard(DONE if ok else FAILED).write_text(
                f"exit={rc} wall={hms(wall)} progress={msg}\n" + (f"error={err}\n" if err else ""))
            try:
                wandb.alert(title=f"{RUN_DIR.name} finished" if ok else f"{RUN_DIR.name} FAILED",
                            text=text,
                            level=wandb.AlertLevel.INFO if ok else wandb.AlertLevel.ERROR)
            except Exception as ae:
                print(f"[ALERT] could not send final alert: {ae}", file=sys.stderr)
            print(f"[ALERT] {'DONE' if ok else 'FAILED'} exit={rc} wall={hms(wall)} {msg}",
                  flush=True)
        return rc
    finally:
        try:
            run.finish()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
