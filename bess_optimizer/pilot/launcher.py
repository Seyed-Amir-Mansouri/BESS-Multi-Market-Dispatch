"""Open the owner's local dashboard after its server is ready."""

import socket
import subprocess
import webbrowser
from time import monotonic, sleep
from urllib.request import ProxyHandler, build_opener


def available_port(preferred):
    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", preferred))
        except OSError:
            listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def open_when_ready(command, port):
    url = f"http://127.0.0.1:{port}/"
    http = build_opener(ProxyHandler({}))
    with subprocess.Popen(command) as server:
        try:
            deadline = monotonic() + 60
            while server.poll() is None and monotonic() < deadline:
                try:
                    with http.open(url + "_stcore/health", timeout=1) as response:
                        ready = response.status == 200 and response.read().strip() == b"ok"
                except OSError:
                    ready = False
                if ready:
                    print(f"Dashboard ready at {url}", flush=True)
                    try:
                        opened = webbrowser.open(url)
                    except (OSError, webbrowser.Error):
                        opened = False
                    if not opened:
                        print(f"Open {url} in your browser.", flush=True)
                    break
                sleep(.25)
            else:
                if server.poll() is not None:
                    print("The dashboard server could not start. Check the message above.", flush=True)
                    return server.returncode or 1
                print(f"The dashboard is taking longer than expected. Open {url} after the server starts.", flush=True)
            return server.wait()
        except KeyboardInterrupt:
            try:
                return server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.terminate()
                return server.wait()
