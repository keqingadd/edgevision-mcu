"""x86 上把 core/ 编成 DLL，验证 C 实现的 int8 推理与 model/reference.py 逐位一致。"""
import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import REPO

ART = REPO / "model" / "artifacts" / "quant_bottle.npz"   # 固件里烧的是 bottle 权重
# MinGW 的驱动按 ANSI 代码页解析自身安装路径，安装目录含中文时链接器找不到
# crt*.o / -lmsvcrt，所以优先用纯 ASCII 路径下的副本（C:/mingw64real）。
GCC_CANDIDATES = [
    Path("C:/mingw64real/bin/gcc.exe"),
    Path("D:/求职资料/_tools/mingw64/bin/gcc.exe"),
    Path("/usr/bin/gcc"),
]


def _gcc() -> Path | None:
    for c in GCC_CANDIDATES:
        if c.exists():
            return c
    return None


@pytest.fixture(scope="module")
def lib():
    gcc = _gcc()
    if gcc is None or not ART.exists():
        pytest.skip("缺 gcc 或 model/artifacts/quant_bottle.npz")
    # 链接器同样按 ANSI 解析路径：输出到纯 ASCII 的临时目录，不落进含中文的仓库路径
    out = Path(tempfile.gettempdir()) / ("libmodel.dll" if sys.platform == "win32" else "libmodel.so")
    cmd = [str(gcc), "-O2", "-shared", "-Icore", "-o", str(out),
           "core/model.c", "core/preprocess.c"]
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    if proc.returncode:
        pytest.skip(f"gcc 编译失败：{proc.stderr[-400:]}")
    if not out.exists():
        pytest.skip("gcc 未产出 DLL")
    dll = ctypes.CDLL(str(out))
    dll.model_forward.argtypes = [ctypes.POINTER(ctypes.c_int8),
                                  ctypes.POINTER(ctypes.c_int8),
                                  ctypes.POINTER(ctypes.c_int32)]
    dll.model_forward.restype = ctypes.c_int
    return dll


def test_c_matches_python_reference(lib):
    from model.reference import forward

    q = dict(np.load(ART))
    rng = np.random.default_rng(0)
    img = rng.integers(-128, 128, size=(96, 96), dtype=np.int8)

    src = (ctypes.c_int8 * img.size)(*img.reshape(-1).tolist())
    grid = (ctypes.c_int8 * 16)()
    logits = (ctypes.c_int32 * 2)()
    lib.model_forward(src, grid, logits)

    py_grid, py_logits = forward(q, img)
    assert list(logits) == [int(v) for v in py_logits], "logits 必须逐位一致"
    assert list(grid) == [int(v) for v in np.asarray(py_grid).reshape(-1)], "grid 必须逐位一致"
