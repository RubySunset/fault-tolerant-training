import argparse
import http.server
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Optional


log = logging.getLogger("lighthouse")


@dataclass
class Member:
    worker_id: str
    host: str
    last_hb: float


@dataclass
class Quorum:
    version: int
    members: list[str]
    master_addr: str
    master_port: int


@dataclass
class State:
    min_replicas: int
    timeout_s: float
    port_base: int
    members: dict[str, Member] = field(default_factory=dict)
    quorum: Optional[Quorum] = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    cv: threading.Condition = field(init=False)

    def __post_init__(self):
        self.cv = threading.Condition(self.lock)


def reconfigure(s: State) -> None:
    now = time.time()
    dead = [w for w, m in s.members.items() if now - m.last_hb > s.timeout_s]
    for w in dead:
        log.info("evicting %s (no heartbeat for %.1fs)", w, now - s.members[w].last_hb)
        del s.members[w]

    alive = sorted(s.members.keys())
    if len(alive) < s.min_replicas:
        return

    if s.quorum is not None and s.quorum.members == alive:
        return

    next_v = (s.quorum.version + 1) if s.quorum else 1
    master = s.members[alive[0]].host
    port = s.port_base + (next_v % 1000)
    s.quorum = Quorum(version=next_v, members=alive, master_addr=master, master_port=port)
    log.info("quorum v=%d size=%d master=%s:%d members=%s",
             next_v, len(alive), master, port, alive)
    s.cv.notify_all()


def reaper(s: State) -> None:
    while True:
        time.sleep(0.5)
        with s.lock:
            reconfigure(s)


def _quorum_assignment(q: Quorum, worker_id: str) -> Optional[dict]:
    if worker_id not in q.members:
        return None
    return {
        "version": q.version,
        "rank": q.members.index(worker_id),
        "world_size": len(q.members),
        "master_addr": q.master_addr,
        "master_port": q.master_port,
        "members": q.members,
    }


class Handler(http.server.BaseHTTPRequestHandler):
    state: State = None

    def log_message(self, fmt, *args):
        log.debug(fmt % args)

    def _read(self) -> dict:
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n).decode()) if n else {}

    def _send(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        s = self.state
        if self.path == "/join":
            req = self._read()
            wid, host = req["worker_id"], req["host"]
            wait = float(req.get("wait_s", 30.0))
            deadline = time.time() + wait
            with s.lock:
                s.members[wid] = Member(wid, host, time.time())
                reconfigure(s)
                while True:
                    s.members[wid].last_hb = time.time()
                    a = s.quorum and _quorum_assignment(s.quorum, wid)
                    if a is not None:
                        return self._send(200, a)
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        return self._send(408, {"error": "join timeout"})
                    s.cv.wait(timeout=min(remaining, s.timeout_s / 2))

        if self.path == "/heartbeat":
            req = self._read()
            wid = req["worker_id"]
            known_v = int(req.get("known_version", 0))
            with s.lock:
                if wid in s.members:
                    s.members[wid].last_hb = time.time()
                if s.quorum is None:
                    return self._send(200, {"version": 0, "in_quorum": False})
                a = _quorum_assignment(s.quorum, wid)
                if a is None:
                    return self._send(200, {"version": s.quorum.version, "in_quorum": False})
                a["in_quorum"] = True
                a["changed"] = a["version"] != known_v
                return self._send(200, a)

        self._send(404, {"error": "not found"})

    def do_GET(self):
        s = self.state
        if self.path == "/quorum":
            with s.lock:
                if s.quorum is None:
                    return self._send(200, {"version": 0, "members": []})
                return self._send(200, {
                    "version": s.quorum.version,
                    "members": s.quorum.members,
                    "master_addr": s.quorum.master_addr,
                    "master_port": s.quorum.master_port,
                })
        self._send(404, {"error": "not found"})


class ThreadedServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bind", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--min-replicas", type=int, required=True)
    p.add_argument("--timeout-s", type=float, default=5.0)
    p.add_argument("--master-port-base", type=int, default=29500)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [LH] %(message)s")
    state = State(min_replicas=args.min_replicas, timeout_s=args.timeout_s,
                  port_base=args.master_port_base)
    Handler.state = state

    threading.Thread(target=reaper, args=(state,), daemon=True).start()
    log.info("listening on %s:%d (min_replicas=%d, timeout=%.1fs)",
             args.bind, args.port, args.min_replicas, args.timeout_s)
    ThreadedServer((args.bind, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
