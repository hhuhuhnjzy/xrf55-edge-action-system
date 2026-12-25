"""Package the current application with stable filenames and timestamps."""
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "download" / "XRF55-offline.zip"
GUIDE = """XRF55 RFID 室内动作识别系统

解压后用新版 Chrome 或 Edge 打开 index.html。程序和数据都在 HTML 内，无需联网。
1. 在「动作识别」回放走路片段。
2. 在「模型版本」点「模拟错标」，再点「验证正确标签」。比较两次验证结果，发布通过的候选。
3. 回到「动作识别」，选择「开合跳示例」，点击「识别片段」。可在「模型版本」回滚。
4. 「性能评测」可在本机重新计算测试结果。「GPU 对照实验」展示离线实验记录。

数据来自 Wang 等人的 XRF55 场景 1。使用了 RFID 录制窗口及由它们计算的 136 维特征。
来源 https://www.kaggle.com/datasets/xrfdataset/xrf55/versions/3
论文 https://doi.org/10.1145/3643543
数据许可 CC BY-NC 4.0 https://creativecommons.org/licenses/by-nc/4.0/
源码 https://github.com/hhuhuhnjzy/xrf55-edge-action-system
"""


def package():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        page = Path(temp) / "index.html"
        subprocess.run(["node", ROOT / "scripts/build.mjs", page], check=True, stdout=subprocess.DEVNULL)
        archive = Path(temp) / TARGET.name
        with ZipFile(archive, "w") as bundle:
            for name, content in (("index.html", page.read_bytes()), ("README.txt", GUIDE.encode("utf-8"))):
                entry = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                bundle.writestr(entry, content, compress_type=ZIP_DEFLATED, compresslevel=9)
        TARGET.write_bytes(archive.read_bytes())
    print(TARGET)


if __name__ == "__main__":
    package()
