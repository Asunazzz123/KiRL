"""Render a self-contained SVG from the per-step PPO critic comparison CSV."""

import argparse
import csv
import math
from html import escape
from pathlib import Path

SERIES = {
    "joint": ("共享联合更新", "#405883", "", 4.5),
    "orthogonal": ("共享主干正交化", "#007D72", "12 6", 3.5),
    "independent": ("独立主干", "#C45419", "3 6", 2.8),
    "reverse": ("反向正交化", "#9333b8", "8 5 1 5", 2.6),
}
PANELS = [
    ("固定集的价值预测误差", "预测 V 与固定目标的均方误差，越低越好", "probe_mse", None),
    (
        "固定集的正负样本预测差",
        "正奖励回答的平均 V 减去零奖励回答的平均 V，按有效 token 统计",
        "probe_pos_mean",
        "probe_neg_mean",
    ),
    ("训练批次的误差改善量", "同批次更新前的 MSE 减去更新后的 MSE，正值表示改善", "train_mse_pre", "train_mse_post"),
    ("价值头的 L₂ 范数", "合并统计价值头的权重和偏置，范数大小不直接反映预测质量", "head_norm", None),
]


def load(path):
    rows = {mode: {} for mode in SERIES}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            mode, step = row["mode"], int(row["step"])
            if mode not in rows or step < 0 or step in rows[mode]:
                raise ValueError(f"Unknown mode, negative step or duplicate row at {mode} / {step}")
            rows[mode][step] = row
    if not rows["reverse"]:
        del rows["reverse"]
    if not all(rows.values()):
        raise ValueError("Expected joint, orthogonal and independent experiments")
    return rows


def metric(row, left, right):
    def number(key):
        raw = (row[key] or "").strip()
        return math.nan if raw.lower() in {"", "none", "null", "na", "n/a"} else float(raw)

    if left == "standardized_separation":
        std = number("probe_std")
        return number("probe_separation") / std if std else math.nan
    return number(left) - (number(right) if right else 0.0)


def scale(values):
    """Keep close curves visible. Show the offset explicitly for near-constant series."""
    lo, hi = min(values), max(values)
    span = hi - lo or abs(hi) * 0.1 or 1.0
    offset = lo if abs(lo) > 1e3 * span else 0.0
    lo, hi = lo - offset, hi - offset
    if lo == hi:
        lo, hi = lo - span / 2, hi + span / 2
    unit = 10 ** math.floor(math.log10(span / 4))
    stride = next(k * unit for k in (1, 2, 2.5, 5, 10) if k * unit >= span / 4)
    first, last = math.floor(lo / stride + 1e-10), math.ceil(hi / stride - 1e-10)
    power = math.floor(math.log10(max(abs(first), abs(last)) * stride))
    if -1 <= power <= 2:
        power = 0
    note = f"{offset:.10g} + " if offset else ""
    if power:
        note += "刻度 × 10" + str(power).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    elif offset:
        note += "刻度"
    ticks = [(i * stride + offset, f"{i * stride / 10**power:.8g}") for i in range(first, last + 1)]
    return ticks, note


def marker(x, y, mode, title, scale_factor=1.0):
    # Nested outlines keep coincident observations visible without shifting the data.
    color = SERIES[mode][1]
    shape = {
        "joint": f'<circle r="6.7" stroke="{color}" stroke-width="2" fill="white"/>',
        "orthogonal": f'<path d="M0 -5 L5 0 L0 5 L-5 0 Z" stroke="{color}" stroke-width="2" fill="white"/>',
        "independent": f'<circle r="2.8" fill="{color}"/>',
        "reverse": f'<rect x="-9" y="-9" width="18" height="18" stroke="{color}" stroke-width="2" fill="none"/>',
    }
    resize = f" scale({scale_factor:.3f})" if scale_factor < 1 else ""
    return f'<g transform="translate({x:.3f} {y:.3f}){resize}"><title>{escape(title)}</title>{shape[mode]}</g>'


def draw(rows):
    steps = max(max(series) for series in rows.values())
    if steps < 1:
        raise ValueError("Expected at least one update")
    # Label the endpoint even for a short final interval. Keep all observations on the lines.
    step_ticks = range(steps + 1) if steps <= 10 else [*range(0, steps - 1, 5), steps]
    mark_scale = min(1.0, 21 / steps)
    heading = f"PPO 前 {steps} 步的 Critic 变化"
    reverse = "reverse" in rows
    panels = PANELS.copy()
    if reverse and steps == 30:
        panels.append(("第 18–30 步的固定集 MSE", "图 01 后段的局部放大，纵轴独立缩放", "probe_mse", None))
        panels.append(
            (
                "标准化正负样本预测差",
                "正负预测差除以全部有效 token 的 V 标准差，初始值未定义",
                "standardized_separation",
                None,
            )
        )
    height = 154 + 398 * math.ceil(len(panels) / 2)
    names = {mode: SERIES[mode][0] for mode in rows}
    if reverse:
        names["orthogonal"] = "正向正交化"
    description = "、".join(names.values())
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="{height}" viewBox="0 0 1360 {height}" role="img">',
        f"<title>{heading}</title>",
        f"<desc>比较{description}的固定集误差、正负样本预测差、训练批误差改善量与价值头范数。</desc>",
        (
            '<style>text{font-family:Arial,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;'
            "font-variant-numeric:tabular-nums}path{stroke-linejoin:round;stroke-linecap:round}</style>"
        ),
        f'<rect width="1360" height="{height}" fill="#F2F5F8" rx="16"/>',
    ]

    def label(x, y, text, size=16, color="#52657B", weight=400, anchor="start"):
        body.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{escape(text)}</text>'
        )

    def line(points, mode):
        _, color, dash, width = SERIES[mode]
        pattern = f' stroke-dasharray="{dash}"' if dash else ""
        body.append(f'<path d="{points}" stroke="{color}" stroke-width="{width}" fill="none"{pattern}/>')

    label(36, 38, "KiRL     /     PPO     /     优化方法对照", 16, "#007D72", 600)
    label(34, 82, heading, 34, "#152D45", 700)
    for idx, (mode, name) in enumerate(names.items()):
        x = 722 + (idx + 3 - len(names)) * 218
        line(f"M{x} 63 h46", mode)
        body.append(marker(x + 23, 63, mode, name))
        label(x + 58, 69, name, 18, SERIES[mode][1], 600)

    for idx, (title, description, left, right) in enumerate(panels):
        x, y = 28 + 664 * (idx % 2), 110 + 398 * (idx // 2)
        zoom = idx == len(PANELS)
        first, width = (18 if zoom else 0), 640
        body.append(f'<rect x="{x}" y="{y}" width="{width}" height="378" rx="14" fill="#fff" stroke="#DDE5EC"/>')
        label(x + 24, y + 38, f"{idx + 1:02}", 18, "#007D72", 700)
        label(x + 60, y + 39, title, 22, "#152D45", 600)
        label(x + 24, y + 68, description)
        curves = {
            mode: {step: metric(row, left, right) for step, row in series.items() if step >= first}
            for mode, series in rows.items()
        }
        values = [v for curve in curves.values() for v in curve.values() if math.isfinite(v)]
        if not values:
            label(x + width / 2, y + 200, "无有效观测值", 17, anchor="middle")
            continue
        ticks, note = scale(values)
        label(x + width - 24, y + 38, note, 15, anchor="end")
        x0, x1, y0, y1 = x + 98, x + width - 32, y + 99, y + 276

        def ordinate(value, low=ticks[0][0], high=ticks[-1][0], bottom=y1, height=y1 - y0):
            return bottom - (value - low) / (high - low) * height

        for value, tick in ticks:
            yy = ordinate(value)
            stroke = "#A0B1C3" if value == 0 else "#E2E8EE"
            body.append(f'<path d="M{x0} {yy:.3f} H{x1}" stroke="{stroke}" stroke-width="1.2"/>')
            label(x0 - 16, yy + 5, tick, 15, anchor="end")
        for step in range(first, steps + 1) if zoom else step_ticks:
            xx = x0 + (x1 - x0) * (step - first) / (steps - first)
            label(xx, y1 + 29, str(step), 15, anchor="middle")

        marks = []
        for mode, curve in curves.items():
            segments = []
            move = "M"
            for step in range(first, steps + 1):
                value = curve.get(step, math.nan)
                if not math.isfinite(value):
                    move = "M"
                    continue
                xx, yy = x0 + (x1 - x0) * (step - first) / (steps - first), ordinate(value)
                segments.append(f"{move}{xx:.3f} {yy:.3f}")
                move = "L"
                title_text = f"{names[mode]} · 第 {step} 步 · {value:.10g}"
                if reverse and steps == 30 and not zoom and step % 3 != 0:
                    # Retain every point and tooltip while reducing overlap on the four lines.
                    marks.append(
                        f'<circle cx="{xx:.3f}" cy="{yy:.3f}" r="4" fill="transparent">'
                        f"<title>{escape(title_text)}</title></circle>"
                    )
                else:
                    marks.append(marker(xx, yy, mode, title_text, 0.85 if zoom else mark_scale))
            if segments:
                line(" ".join(segments), mode)
        body.extend(marks)

        body.append(f'<path d="M{x + 23} {y + 322} h{width - 46}" stroke="#E2E8EE"/>')
        label(x + 24, y + 355, "最低点" if zoom else f"第 {steps} 步", 16, weight=600)
        for j, (mode, curve) in enumerate(curves.items()):
            value = curve.get(steps, math.nan)
            text = format(value, ".6g" if reverse else ".7g") if math.isfinite(value) else "—"
            xx = x + 107 + 133 * j if reverse else x + 130 + 168 * j
            if zoom:
                best = min(((v, i) for i, v in curve.items() if math.isfinite(v)), default=None)
                text = f"第 {best[1]} 步" if best else "—"
            body.append(marker(xx, y + 349, mode, names[mode]))
            label(xx + 16, y + 355, text, 16 if reverse else 17, SERIES[mode][1], 600)
    label(
        36,
        height - 25,
        "横轴为优化步数，0 表示初始状态。底行数值按图例顺序列出，均为原始单位。曲线重合时标记嵌套显示。",
        16,
    )
    body.append("</svg>")
    return "\n".join(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps_csv", type=Path)
    parser.add_argument("output_svg", type=Path)
    args = parser.parse_args()
    args.output_svg.parent.mkdir(parents=True, exist_ok=True)
    args.output_svg.write_text(draw(load(args.steps_csv)), encoding="utf-8")
