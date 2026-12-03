"""串口帧协议的单元测试：与 firmware/camera.c 的线上格式保持一致。"""
from host.protocol import FrameParser, build_frame, crc16, crc16_update, parse_result_line


def test_crc16_known_vector():
    # CRC-16/CCITT-FALSE: "123456789" -> 0x29B1
    crc = 0xFFFF
    for ch in b"123456789":
        crc = crc16_update(crc, ch)
    assert crc == 0x29B1
    assert crc16(b"123456789") == 0x29B1


def test_build_frame_layout():
    payload = bytes(range(256)) * 144  # 36864 字节 = 192*192
    frame = build_frame(7, 192, 192, payload)
    # AA 55 | len(u16) | seq(u16) | w | h | payload | crc(u16)
    assert frame[0:2] == b"\xaa\x55"
    assert int.from_bytes(frame[2:4], "little") == len(payload)
    assert int.from_bytes(frame[4:6], "little") == 7
    assert frame[6] == 192 and frame[7] == 192
    assert len(frame) == 8 + len(payload) + 2
    assert frame[8:8 + len(payload)] == payload
    # CRC 覆盖 seq/w/h/payload，不覆盖帧头与长度
    assert int.from_bytes(frame[-2:], "little") == crc16(frame[4:8 + len(payload)])


def test_build_frame_rejects_oversize():
    import pytest
    with pytest.raises(ValueError):
        build_frame(1, 192, 192, bytes(0x10000))
    with pytest.raises(ValueError):
        build_frame(0x10000, 192, 192, b"")


def test_parser_handles_split_and_noise():
    payload = bytes([(i * 7) & 0xFF for i in range(192 * 192)])
    frame = build_frame(3, 192, 192, payload)
    parser = FrameParser()
    got = []
    stream = b"\x00\xff" + frame + b"junk"
    for i in range(0, len(stream), 997):  # 故意切碎
        got.extend(parser.feed(stream[i:i + 997]))
    assert len(got) == 1
    f = got[0]
    assert f["seq"] == 3 and f["width"] == 192 and f["height"] == 192
    assert f["payload"] == payload
    assert parser.ok == 1 and parser.bad == 0


def test_parser_counts_bad_crc():
    payload = bytes(192 * 192)
    frame = bytearray(build_frame(1, 192, 192, payload))
    frame[-1] ^= 0xFF
    parser = FrameParser()
    assert parser.feed(bytes(frame)) == []
    assert parser.bad == 1 and parser.ok == 0


def test_parse_result_line():
    line = "RES seq=7 score=1000 thr=500 v=1 grid=" + ",".join(["7f"] * 16)
    r = parse_result_line(line)
    assert r["seq"] == 7 and r["score"] == 1000 and r["thr"] == 500 and r["v"] == 1
    assert len(r["grid"]) == 16 and max(r["grid"]) == 127
    assert parse_result_line("EVBOOT edgevision-mcu") is None
    # 以 RES 开头但字段缺失：保留原文，不假装解析成功
    junk = parse_result_line("RES garbage")
    assert junk is not None and junk["raw"] == "RES garbage" and "seq" not in junk
