"""端到端：真固件在 Renode 里跑，喂 192x192 帧，断言串口回报。

有 MVTec 数据时用真实图片（并断言缺陷分高于良品）；
没有数据时（如 CI）用合成帧，只验证协议与数值范围。
"""
import numpy as np
import pytest

from host.camera_frames import DATA, sample_frames, to_frame192
from host.renode_runner import default_renode

from tests.conftest import FIRMWARE_ELF

pytestmark = pytest.mark.slow


def synthetic_frame(kind: str) -> bytes:
    yy, xx = np.mgrid[0:192, 0:192].astype(np.float32)
    base = 120 + 40 * np.sin(xx / 24.0) * np.cos(yy / 30.0)
    if kind == "defect":
        base += 90 * np.exp(-(((xx - 96) / 6.0) ** 2 + ((yy - 96) / 26.0) ** 2))
    return np.clip(base, 0, 255).astype(np.uint8).tobytes()


@pytest.fixture(scope="module")
def session():
    renode = default_renode()
    if renode is None or not FIRMWARE_ELF.exists():
        pytest.skip("缺 Renode 或 build/firmware.elf")
    from host.renode_runner import RenodeSession
    with RenodeSession(elf=FIRMWARE_ELF, renode=renode) as s:
        yield s


def _frames():
    if (DATA / "bottle").exists():
        return [(name, label, to_frame192(p)) for name, label, p in sample_frames("bottle", per_kind=1)]
    return [("synthetic/good", 0, synthetic_frame("good")),
            ("synthetic/defect", 1, synthetic_frame("defect"))]


def test_reports_valid_result(session):
    for seq, (name, label, payload) in enumerate(_frames()[:2], start=1):
        session.send_frame(seq, payload)
        res = session.read_result()
        assert res["seq"] == seq, name
        assert 0 <= res["score"] <= 999999
        assert res["v"] == (1 if res["score"] >= res["thr"] else 0)
        assert len(res["grid"]) == 16
        assert max(res["grid"]) <= 127


def test_defect_scores_higher_than_good(session):
    """真实图片：至少一类缺陷的分数要高于良品（contamination 这类弱缺陷本来就可能漏）。"""
    if not (DATA / "bottle").exists():
        pytest.skip("无 MVTec 数据，跳过真实图片的分数比较")
    items = sample_frames("bottle", per_kind=1)
    good = [p for _, label, p in items if label == 0]
    bad = [p for _, label, p in items if label == 1]
    scores = {"good": [], "defect": []}
    for seq, p in enumerate(good + bad, start=100):
        session.send_frame(seq, to_frame192(p))
        scores["defect" if p in bad else "good"].append(session.read_result()["score"])
    print("good", scores["good"], "defect", scores["defect"])
    assert max(scores["defect"]) > max(scores["good"]), scores
