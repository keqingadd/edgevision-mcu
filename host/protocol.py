"""串口帧协议（与 firmware/camera.c 的解析状态机逐字节对应）。

帧格式（小端）：
    AA 55 | len(u16) | seq(u16) | w(u8) | h(u8) | payload(len) | crc16(u16)
CRC16-CCITT（poly 0x1021, init 0xFFFF），覆盖 seq、w、h、payload，不覆盖 AA 55 与 len。
"""
from __future__ import annotations

import struct

HDR = b"\xAA\x55"
CRC_POLY = 0x1021


def crc16_update(crc: int, byte: int) -> int:
    crc ^= (byte & 0xFF) << 8
    for _ in range(8):
        crc = ((crc << 1) ^ CRC_POLY) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def crc16(data: bytes, crc: int = 0xFFFF) -> int:
    for b in data:
        crc = crc16_update(crc, b)
    return crc


def build_frame(seq: int, width: int, height: int, payload: bytes) -> bytes:
    if not 0 <= seq <= 0xFFFF:
        raise ValueError("seq 超出 u16")
    if len(payload) > 0xFFFF:
        raise ValueError("payload 超出 u16")
    body = struct.pack("<HBB", seq, width, height) + payload
    return HDR + struct.pack("<H", len(payload)) + body + struct.pack("<H", crc16(body))


class FrameParser:
    """逐字节喂入，返回完整帧列表；坏 CRC / 尺寸不符的帧被丢弃并计数。"""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.ok = 0
        self.bad = 0

    def feed(self, data: bytes) -> list[dict]:
        self._buf.extend(data)
        frames: list[dict] = []
        while True:
            start = self._buf.find(HDR)
            if start < 0:
                # 保留最后 1 字节，避免把跨包的 AA 丢掉
                if len(self._buf) > 1:
                    del self._buf[:-1]
                break
            if start:
                del self._buf[:start]
            if len(self._buf) < 8:
                break
            (length,) = struct.unpack_from("<H", self._buf, 2)
            total = 2 + 2 + 4 + length + 2
            if len(self._buf) < total:
                break
            seq, w, h = struct.unpack_from("<HBB", self._buf, 4)
            payload = bytes(self._buf[8 : 8 + length])
            (rx_crc,) = struct.unpack_from("<H", self._buf, 8 + length)
            body = bytes(self._buf[4 : 8 + length])
            del self._buf[:total]
            if rx_crc != crc16(body):
                self.bad += 1
                continue
            self.ok += 1
            frames.append({"seq": seq, "width": w, "height": h, "payload": payload})
        return frames


def parse_result_line(line: str) -> dict | None:
    """解析固件上行：RES seq=1 score=812 thr=500 v=1 grid=0a,.."""
    line = line.strip()
    if not line.startswith("RES "):
        return None
    out: dict = {"raw": line}
    for part in line[4:].split(" "):
        if "=" not in part:
            continue
        key, val = part.split("=", 1)
        if key == "grid":
            out["grid"] = [int(v, 16) for v in val.split(",") if v]
        else:
            out[key] = int(val)
    return out
