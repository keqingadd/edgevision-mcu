"""在 Renode 里跑真固件，通过两个 TCP socket 当串口用。

Renode 侧：CreateServerSocketTerminal 6001 -> usart2（相机下行）
          CreateServerSocketTerminal 6002 -> usart1（结果上行）
"""
from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path

from host.protocol import build_frame, parse_result_line

REPO = Path(__file__).resolve().parents[1]


def default_renode() -> Path | None:
    env = os.environ.get("RENODE_PATH")
    if env and Path(env).exists():
        return Path(env)
    for cand in [
        Path("D:/求职资料/_tools/renode_1.17.1-portable/renode.exe"),
        REPO / "tools" / "renode" / "renode",
    ]:
        if cand.exists():
            return cand
    return None


class RenodeSession:
    def __init__(self, elf: Path | None = None, renode: Path | None = None,
                 cam_port: int = 6001, out_port: int = 6002) -> None:
        self.elf = Path(elf or REPO / "build" / "firmware.elf")
        self.renode = Path(renode or default_renode() or "")
        self.cam_port = cam_port
        self.out_port = out_port
        self.proc: subprocess.Popen | None = None
        self.cam: socket.socket | None = None
        self.out: socket.socket | None = None
        self._buf = ""

    def _resc(self) -> str:
        return (f':name: edgevision-mcu\n'
                f'mach create "edgevision"\n'
                f'machine LoadPlatformDescription @platforms/boards/stm32f4_discovery.repl\n'
                f'sysbus LoadELF @{self.elf.as_posix()}\n'
                f'emulation CreateServerSocketTerminal {self.cam_port} "cam" false\n'
                f'emulation CreateServerSocketTerminal {self.out_port} "out" false\n'
                f'connector Connect sysbus.usart2 cam\n'
                f'connector Connect sysbus.usart1 out\n'
                f'start\n')

    def __enter__(self) -> "RenodeSession":
        if not self.renode.exists():
            raise RuntimeError("找不到 renode 可执行文件，设置 RENODE_PATH")
        script = REPO / "build" / "edgevision.resc"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(self._resc(), encoding="utf-8")
        self.proc = subprocess.Popen(
            [str(self.renode), "--disable-xwt", "-e", f"i @{script.as_posix()}"],
            cwd=str(self.renode.parent), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.cam = self._connect(self.cam_port)
        self.out = self._connect(self.out_port)
        self.out.settimeout(60)
        return self

    def _connect(self, port: int, timeout: float = 60.0) -> socket.socket:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                return socket.create_connection(("127.0.0.1", port), timeout=5)
            except OSError:
                time.sleep(0.3)
        raise TimeoutError(f"Renode 端口 {port} 未就绪")

    def send_frame(self, seq: int, pixels192: bytes) -> None:
        assert len(pixels192) == 192 * 192
        self.cam.sendall(build_frame(seq, 192, 192, pixels192))

    def read_result(self, timeout: float = 90.0) -> dict:
        assert self.out is not None
        self.out.settimeout(5)
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                chunk = self.out.recv(4096).decode("ascii", "replace")
            except socket.timeout:
                continue
            self._buf += chunk
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                parsed = parse_result_line(line)
                if parsed:
                    return parsed
        raise TimeoutError("等固件结果超时")

    def __exit__(self, *exc) -> None:
        for s in (self.cam, self.out):
            try:
                if s:
                    s.close()
            except OSError:
                pass
        if self.proc and self.proc.poll() is None:
            subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                           capture_output=True, check=False)
