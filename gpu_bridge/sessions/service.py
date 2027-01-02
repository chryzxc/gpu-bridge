"""Socket-activated CPU worker. Never opens a listener or selects a device."""
import os
import fcntl
from pathlib import Path
import socket
import stat
import sys
from threading import Thread

from gpu_bridge.routing.automatic import trusted
from gpu_bridge.sessions.shared import Session, serve_listener


def supervisor(session, fd):
    """A private inherited pipe cancels on a byte, EOF or read failure."""
    def watch():
        try:
            os.read(fd, 1)
        except OSError:
            pass
        finally:
            session.cancel()
            os.close(fd)

    thread = Thread(target=watch, daemon=True)
    thread.start()
    return thread


def activated(factory, *, cancel_fd=None):
    if (os.environ.get("LISTEN_PID") != str(os.getpid())
            or os.environ.get("LISTEN_FDS") != "1"):
        return 2
    path = Path(os.environ.get("XDG_RUNTIME_DIR", "")) / "gpu-bridge" / "queue"
    if not trusted(path):
        return 2
    try:
        if cancel_fd is not None:
            if (cancel_fd == 3 or not stat.S_ISFIFO(os.fstat(cancel_fd).st_mode)
                    or fcntl.fcntl(cancel_fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY):
                return 2
            os.set_inheritable(cancel_fd, False)
        with socket.socket(fileno=3) as server:
            server.set_inheritable(False)
            if (server.family != socket.AF_UNIX or server.type != socket.SOCK_STREAM
                    or not server.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
                    or server.getsockname() != str(path)):
                return 2
            with factory() as session:
                if cancel_fd is not None:
                    supervisor(session, cancel_fd)
                serve_listener(session, server)
    except (OSError, ValueError):
        return 1
    return 0


def main():
    if len(sys.argv) != 1:
        return 2
    events = sys.stderr if os.environ.get('GPU_BRIDGE_EVENTS') == '1' else None
    return activated(lambda: Session(backend="native", seconds=60, events=events))


if __name__ == "__main__":
    sys.exit(main())
