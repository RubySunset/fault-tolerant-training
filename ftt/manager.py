import json
import socket
import threading
import time
import urllib.request


def host_ip_to(target: str) -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((target, 1))
        return s.getsockname()[0]
    finally:
        s.close()


class Manager:
    def __init__(self, lighthouse_url: str, worker_id: str, host: str, hb_interval: float = 1.0):
        self.url = lighthouse_url.rstrip("/")
        self.worker_id = worker_id
        self.host = host
        self.hb_interval = hb_interval
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.assignment: dict | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._on_change_cb = None

    def on_quorum_change(self, callback) -> None:
        self._on_change_cb = callback

    def _post(self, path: str, body: dict, timeout: float = 30.0) -> dict:
        req = urllib.request.Request(
            f"{self.url}{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())

    def join(self, wait_s: float = 120.0) -> dict:
        a = self._post(
            "/join",
            {"worker_id": self.worker_id, "host": self.host, "wait_s": wait_s},
            timeout=wait_s + 5.0,
        )
        with self.lock:
            self.assignment = a
            self.cv.notify_all()
        return a

    def _hb_loop(self) -> None:
        while not self._stop.is_set():
            try:
                with self.lock:
                    known_v = self.assignment["version"] if self.assignment else 0
                a = self._post("/heartbeat", {"worker_id": self.worker_id, "known_version": known_v}, timeout=5.0)
                if a.get("in_quorum") and a.get("changed"):
                    with self.lock:
                        self.assignment = a
                        self.cv.notify_all()
                    cb = self._on_change_cb
                    if cb is not None:
                        try:
                            cb(a)
                        except Exception:
                            pass
            except Exception:
                pass
            self._stop.wait(self.hb_interval)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._hb_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def current(self) -> dict | None:
        with self.lock:
            return dict(self.assignment) if self.assignment else None

    def wait_for_new_assignment(self, current_version: int, timeout: float = 60.0) -> dict | None:
        deadline = time.time() + timeout
        with self.cv:
            while self.assignment is None or self.assignment["version"] == current_version:
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                self.cv.wait(timeout=remaining)
            return dict(self.assignment)
