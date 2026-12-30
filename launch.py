"""H200 supervisor. Hash-pinned inputs, pod approval, cooperative stop."""

import hashlib
import http.client
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import zipfile
import zlib
from concurrent import futures
from pathlib import Path

OUT = Path("/app/output")
WORK = Path("/tmp/baker")
BLOCK = 8 << 20
START = float(os.getenv("START", time.time()))
LIMIT = min(
    int(os.getenv("LIMIT", "600")), int(os.getenv("END_BY", "1798644120")) - START
)
PLAN = Path("manifest.json")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encode(obj):
    return json.dumps(obj, allow_nan=False).encode()


def inflate(payload, size):
    low = (size + 1) // 2
    buf = bytearray(size)
    buf[::2] = payload[:low]
    buf[1::2] = zlib.decompress(payload[low:])
    return buf


class Direct(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Stop(Exception):
    pass


class Job:
    def __init__(self, mode):
        self.mode = mode
        self.base = os.environ["HUB"] + "/" + mode + "/"
        assert self.base.startswith("https://") and self.base.endswith(
            ".trycloudflare.com/" + mode + "/"
        )
        self.auth = "Bearer " + secrets.token_hex(32)
        self.done = threading.Event()
        self.stop = threading.Event()
        self.workers = []
        self.samples = []
        self.chips = []
        self.rows = []
        self.phase = "register"
        self.summary = {"mode": mode, "rows": self.rows, "chips": self.chips}
        self.oom = 0
        self.bytes = 0
        self.tokens = 0
        self.reason = None
        self.meter = (0, 0, 0)

    def check(self):
        if time.time() - START > LIMIT - 38:
            self.cancel("wall_limit")
        if self.stop.is_set() or (WORK / "STOP").exists():
            raise Stop(self.reason or "STOP")

    def cancel(self, reason):
        self.reason = self.reason or reason
        self.stop.set()
        (WORK / "STOP").touch()

    def http(self, name, data=None, tries=4):
        headers = {"Authorization": self.auth, "Cache-Control": "no-store"}
        if data is not None:
            headers["X-SHA256"] = sha(data)
        req = urllib.request.Request(self.base + name, data=data, headers=headers)
        for i in range(tries):
            if name not in ("event", "summary"):
                self.check()
            try:
                with urllib.request.build_opener(Direct()).open(
                    req, timeout=7 if name in ("event", "summary") else 25
                ) as f:
                    b = f.read()
                    if sha(b) != f.headers["X-SHA256"]:
                        raise OSError("digest mismatch")
                    return b
            except (OSError, http.client.HTTPException):
                if i + 1 == tries:
                    raise
                time.sleep(1 + i)

    def heartbeat(self, phase=None):
        used, free, util = self.meter
        elapsed = max(0.001, time.time() - START)
        event = {
            "phase": phase or self.phase,
            "elapsed": elapsed,
            "workers": len(self.workers),
            "chips_done": len(self.chips),
            "chips_per_min": 60 * len(self.chips) / elapsed,
            "tok_s": self.tokens / elapsed,
            "used_mib": used,
            "free_mib": free,
            "util": util,
            "oom_errors": self.oom,
            "downloaded": self.bytes,
            "seconds_left": max(0, LIMIT - elapsed - 38),
            "metrics": json.loads((OUT / "progress0.json").read_bytes())
            if (OUT / "progress0.json").exists()
            else {},
            "compute_chips_min": 60
            * len(self.chips)
            / max(0.001, sum(r["seconds"] for r in self.chips)),
        }
        print(encode(event).decode(), flush=True)
        if json.loads(self.http("event", encode(event), 2 if phase else 1))["stop"]:
            self.cancel("relay_stop")
            return True
        return False

    def watchdog(self):
        due = 0
        failures = 0
        while not self.done.is_set():
            try:
                self.check()
                if time.monotonic() >= due:
                    due = time.monotonic() + 7
                    self.heartbeat()
                    failures = 0
            except Stop:
                return
            except (OSError, http.client.HTTPException, ValueError, KeyError):
                failures += 1
                if failures >= 2:
                    self.cancel("heartbeat_lost")
            self.done.wait(0.25)

    def meter_loop(self):
        while not self.done.is_set():
            try:
                raw = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,memory.free,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=3,
                    text=True,
                )
                self.meter = tuple(map(int, raw.strip().split(",")))
                self.samples.append((time.monotonic(), self.meter))
            except (OSError, ValueError, subprocess.SubprocessError):
                self.cancel("telemetry_failed")
            self.done.wait(0.25)

    def download(self, key, info):
        p = WORK / key
        with p.open("wb") as f:
            f.truncate(info["size"])

            def chunk(idx):
                b = self.http(f"data/{key}/{idx}")
                size = min(BLOCK, info["size"] - idx * BLOCK)
                if key == "core.pt":
                    b = inflate(b, size)
                assert len(b) == size
                assert os.pwrite(f.fileno(), b, idx * BLOCK) == len(b)
                self.bytes += len(b)

            with futures.ThreadPoolExecutor(16) as pool:
                list(pool.map(chunk, range((info["size"] + BLOCK - 1) // BLOCK)))
        with p.open("rb") as f:
            digest = hashlib.sha256()
            for chunk_data in iter(lambda: f.read(BLOCK), b""):
                self.check()
                digest.update(chunk_data)
            assert digest.hexdigest() == info["sha"]
        if key == "runtime.zip":
            with zipfile.ZipFile(p) as z:
                assert all(
                    not Path(n).is_absolute()
                    and ".." not in Path(n).parts
                    and Path(n).suffix in (".py", ".cu", ".cuh")
                    for n in z.namelist()
                )
                z.extractall(WORK)

    def wait_files(self, files):
        while True:
            self.check()
            for rank, p in enumerate(self.workers):
                err = WORK / f"error{rank}.json"
                if err.exists():
                    info = json.loads(err.read_bytes())
                    self.oom += int(info["oom"])
                    raise RuntimeError(info["message"])
                if p.poll() is not None:
                    raise RuntimeError(f"worker {rank} exited {p.returncode}")
                status = WORK / f"status{rank}"
                if status.is_file():
                    self.tokens = max(
                        self.tokens,
                        sum(int(s.read_text()) for s in WORK.glob("status[0-9]")),
                    )
            if all(f.exists() for f in files):
                return [json.loads(f.read_bytes()) for f in files]
            time.sleep(0.06)

    def run(self):
        while self.http("register", socket.gethostname().encode()) != b"ready":
            self.check()
            time.sleep(2)
        self.phase = "staging"
        print("Python", sys.version.split()[0], flush=True)
        for fn in (self.meter_loop, self.watchdog):
            threading.Thread(target=fn, daemon=True).start()
        plan = json.loads(PLAN.read_bytes())
        self.summary["model_sha"] = plan["core.pt"]["sha"]
        for k in ("runtime.zip", "passages.json", "half_life.json"):
            self.download(k, plan[k])
        # Overlap CUDA compilation and data transfer.
        prep = subprocess.Popen(
            [sys.executable, "-Bu", str(WORK / "farm.py"), "compile"],
            start_new_session=True,
        )

        def observe_compile():
            if prep.wait() != 0:
                self.cancel("CUDA build failed")

        threading.Thread(target=observe_compile, daemon=True).start()
        try:
            self.download("core.pt", plan["core.pt"])
            self.phase = "compile"
            while prep.poll() is None:
                self.check()
                time.sleep(0.25)
            assert prep.returncode == 0, "CUDA build failed"
        finally:
            if prep.poll() is None:
                os.killpg(prep.pid, 15)
        self.summary["staged_s"] = time.time() - START
        task = json.loads((WORK / "passages.json").read_bytes())

        def start(mode):
            self.phase = "warmup-" + mode
            p = subprocess.Popen(
                [sys.executable, "-Bu", str(WORK / "farm.py"), "0", mode],
                stdin=subprocess.PIPE,
                text=True,
            )
            self.workers = [p]
            info = self.wait_files([WORK / ("ready-" + mode + ".json")])[0]
            assert (
                info["layers"] == 20
                and info["fallbacks"]
                == info["post_bos_max_diff"]
                == info["stable_diff"]
                == 0
                and info["state_equal"]
            )
            self.summary[mode + "_device"] = info
            return p

        def compute(p, op, key, arg):
            self.check()
            self.phase = key
            print(json.dumps([op, key, arg]), file=p.stdin, flush=True)
            result = self.wait_files([WORK / (key + ".json")])[0]
            if op == "bake":
                assert (
                    self.http("chip/" + key, (OUT / key).read_bytes()).decode()
                    == result["sha"]
                )
                assert result["active_planes"] == 40
            return result

        # A real interrupt terminates the preflight process. Main cannot start until the host validates it.
        if task.get("verified_preflight"):
            assert task["verified_preflight"]["model_sha"] == self.summary["model_sha"]
            self.summary["verified_preflight"] = task["verified_preflight"]
        else:
            pre = start("pre")
            sample = compute(pre, "bake", "pre.linga2c", [3, 0])
            self.summary["pre_chip"] = sample
            assert sample["admissible"]
            assert self.http("probe", encode(sample)) == b"interrupt"
            (WORK / "pre.stop").touch()
            print(json.dumps(["probe", "ack", None]), file=pre.stdin, flush=True)
            pre.stdin.close()
            assert (
                pre.wait(timeout=15) == 0
                and json.loads((WORK / "ack.json").read_bytes())["ack"]
            )
            self.workers = []
            self.summary.update(
                stop_ack=True, oom_errors=self.oom, pre_elapsed=time.time() - START
            )
            self.phase = "preflight-gate"
            self.heartbeat()
            assert self.http("gate", encode(self.summary)) == b"passed"
            self.check()
            (WORK / "pre.stop").unlink()
        p = start("main")
        production = task["production"]
        arms = [production["index"]] if production else [0, 2, 3, 4, 1, 5]
        for a in arms:
            chips = []
            for i in range(len(task["bank"])):
                key = f"a{a}-i{i}.linga2c"
                result = compute(p, "bake", key, [a, i])
                self.chips.append(result)
                chips.append(result)
                if production:
                    assert result["admissible"]
                self.heartbeat()
            seconds = sum(c["seconds"] for c in chips)
            row = {
                "arm": chips[0]["arm"],
                "seconds": seconds,
                "chips_min": 60 * len(chips) / seconds,
            }
            self.check()
            if not production:
                self.download("queries.json", plan["queries.json"])
                row["predictions"] = compute(p, "eval", f"eval{a}", a)
            self.rows.append(row)
            data = encode(row)
            assert self.http("row/" + str(a), data).decode() == sha(data)
            self.heartbeat()
        self.check()
        self.summary["complete"] = True

    def finish(self):
        self.done.set()
        (WORK / "STOP").touch()
        for p in self.workers:
            if not p.stdin.closed:
                p.stdin.close()
        end = time.time() + 5
        for p in self.workers:
            try:
                p.wait(timeout=max(0.1, end - time.time()))
            except subprocess.TimeoutExpired:
                p.terminate()
        self.summary.update(
            elapsed=time.time() - START, reason=self.reason, oom_errors=self.oom
        )
        self.summary["worker_progress"] = [
            json.loads(p.read_bytes()) for p in sorted(OUT.glob("progress*.json"))
        ]
        data = encode(self.summary)
        (OUT / "summary.json").write_bytes(data)
        try:
            assert self.http("summary", data, 2).decode() == sha(data)
        except (OSError, http.client.HTTPException, AssertionError):
            print("summary relay failed", flush=True)
        print("exit", self.reason, len(self.chips), flush=True)


if __name__ == "__main__":
    assert __debug__ and sys.argv[1] == "run"
    OUT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(mode=0o700)
    job = Job(sys.argv[1])
    try:
        job.run()
    except Exception as e:  # noqa: BLE001 - always preserve partial work
        traceback.print_exc()
        job.cancel(type(e).__name__)
    finally:
        job.finish()
