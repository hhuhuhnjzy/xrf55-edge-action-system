
"""Merge the existing edge demo and the GPU experiment evidence into standalone HTML."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from protocol import ACTION, FOLDS, LABELS, SEEDS

ROOT = Path(__file__).parent


def load(output, name):
    return json.loads((output / (name + ".json")).read_text())


def evidence(output):
    zero = load(output, "zeroshot")
    cal = load(output, "calibration")
    data = dict(labels={key: name for key, (name, _) in ACTION.items()}, labelOrder=LABELS,
                zero=zero["aggregate"], calibration=cal["aggregate"]["fusion_paired"],
                incremental=load(output, "incremental")["aggregate"], distill=load(output, "distillation")["aggregate"])
    data["folds"] = []
    with np.load(output / "zeroshot_predictions.npz", allow_pickle=False) as raw, \
         np.load(output / "calibration_predictions.npz", allow_pickle=False) as calibrated:
        mask_ids = raw["labels_test"]
        if not np.array_equal(raw["keys_test"], calibrated["test_keys"]):
            raise ValueError("Zero-shot results are not aligned")
        for i, unseen in enumerate(FOLDS, start=1):
            mask = np.flatnonzero(np.isin(mask_ids, unseen))
            raw_scores = raw[f"f{i}_s{SEEDS[0]}_fusion_paired_scores"]
            calibrated_scores = calibrated[f"fold{i}_s{SEEDS[0]}_fusion_paired_scores"]
            clips = [dict(key=str(raw["keys_test"][j]), actual=int(mask_ids[j]),
                          raw=raw_scores[j].tolist(), calibrated=calibrated_scores[j].tolist()) for j in mask]
            data["folds"].append(dict(unseen=unseen, clips=clips))
    return data


def build(results, target, node):
    with tempfile.TemporaryDirectory() as temp:
        edge_path = Path(temp) / "edge.html"
        subprocess.run([node, ROOT / "edge/build-demo.cjs", edge_path], check=True, stdout=subprocess.DEVNULL)
        page = edge_path.read_text()
    configured = evidence(results)
    fragment = (ROOT / "ui/gpu_panels.html").read_text()
    before, after = fragment.split("<!-- EDGE_PANEL -->")
    extra = (ROOT / "ui/incremental_table.html").read_text()
    page = page.replace("<title>RFID 动作识别｜边缘增量更新</title>", "<title>XRF55 射频动作识别实验</title>")
    page = page.replace("<h1>RFID 动作识别</h1>", "<h1>XRF55 射频动作识别</h1>")
    page = page.replace("在本机回放 XRF55 窗口，验证并发布新增动作。", "在本机演示类别增量，浏览零样本与数据集蒸馏的 GPU 实测。")
    start = '  <div class="columns">'
    finish = "  <footer>"
    if page.count(start) != 1 or page.count(finish) != 1:
        raise ValueError("Legacy HTML structure changed")
    page = page.replace(start, before + '<section id="edge-lab" role="tabpanel" aria-labelledby="tab-edge">' + start)
    page = page.replace(finish, extra + '</section>' + after + finish)
    payload = json.dumps(configured, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    script = (ROOT / "ui/gpu_demo.js").read_text()
    page = page.replace("</body>", '<script id="gpu-evidence" type="application/json">' + payload +
                        '</script>\n<script>' + script + '</script>\n</body>')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("XRF55三方向_离线演示.html"))
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    build(args.results, args.output, args.node)

