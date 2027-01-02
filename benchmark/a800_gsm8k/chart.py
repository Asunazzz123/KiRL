"""Draw the comparison from summary.tsv. The Megatron-only run stays separate."""

import csv
import math
import sys
from pathlib import Path


def draw(root):
    with (root / "summary.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert not any(r["framework"] == "slime" and r["algo"] == "ppo" for r in rows)
    names = {"kirl": "KiRL", "verl": "verl", "slime": "slime"}
    palette = [
        ("生成与调度", "#2269AD", ("rollout",)),
        ("旧策略", "#7DB7E4", ("old_logp",)),
        ("参考模型", "#8D77C9", ("ref",)),
        ("估值与价值更新", "#CB6F2F", ("values", "critic")),
        ("策略更新", "#167E71", ("actor",)),
        ("权重发布", "#E3B657", ("publish",)),
        ("其他", "#BBC6CC", ("reward", "adv", "other")),
    ]
    upper = 2 * math.ceil(max(float(r["mean_s"]) for r in rows) / 2)
    scale = 785 / upper
    coords = [(r, 154 + index * 56 + int(r["algo"] == "ppo") * 40) for index, r in enumerate(rows)]
    bottom = coords[-1][1] + 40
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {bottom + 55}" role="img">',
        "<title>GSM8K 第 2–20 步平均用时与阶段分解</title>",
        '<style>text{font:16px -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;fill:#203745;font-variant-numeric:tabular-nums}.label{font-weight:600}.sub{font-size:14px;fill:#4E636F}.header{font-size:23px;font-weight:600}</style>',
        '<rect width="100%" height="100%" fill="#fff" rx="10"/>',
    ]

    def label(x, y, content, style="label", anchor="start"):
        body.append(f'<text class="{style}" x="{x}" y="{y}" text-anchor="{anchor}">{content}</text>')

    label(26, 39, "Qwen3.5-4B-Base · 双 A800 每步平均用时", "header")
    label(1050, 38, "GSM8K　/　每步 4 题 × 4 答　/　第 2–20 步", "sub", "end")
    for x, (title, color, _) in zip([27, 202, 334, 480, 689, 835, 974], palette, strict=True):
        body.append(f'<rect x="{x}" y="69" width="14" height="14" rx="2" fill="{color}"/>')
        label(x + 22, 82, title, "sub")
    for n in range(0, upper + 1, max(2, 2 * math.ceil(upper / 16))):
        x = 167 + n * scale
        body.append(f'<path d="M{x},124 V{bottom}" stroke="#E1E7EB"/>')
        label(x, 115, f"{n} s", "sub", "middle")
    seen = set()
    for r, y in coords:
        if r["algo"] not in seen:
            seen.add(r["algo"])
            label(26, y + 5, r["algo"].upper())
            if r["algo"] == "ppo":
                body.append(f'<path d="M26,{y - 48} H1054" stroke="#D6DFE4"/>')
        label(101, y + 5, names[r["framework"]])
        x = 167
        for title, color, keys in palette:
            seconds = sum(float(r.get(k) or 0) for k in keys)
            w = scale * seconds
            if w <= 0:
                continue
            body.append(
                f'<rect x="{x:.3f}" y="{y - 15}" width="{w:.3f}" height="30" fill="{color}"><title>{title} {seconds:.3f} s</title></rect>'
            )
            x += w
        assert abs(x - 167 - float(r["mean_s"]) * scale) < 0.01
        label(1050, y + 5, f"{float(r['mean_s']):.2f} s", "label", "end")
    label(26, bottom + 29, "KiRL PPO 的策略更新包含共享价值头。各框架的生成阶段包含不同的调度与评分工作。", "sub")
    body.append("</svg>")
    (root / "stages.svg").write_text("\n".join(body))


if __name__ == "__main__":
    draw(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/other/a800-gsm8k"))
