"""Generate a visual summary for the Docking task definition."""

from pathlib import Path
import math

from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "documents/experiments/figures/docking_task_definition.png"

W, H = 2400, 1500
SCALE = 2


def color(hex_color: str) -> tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def choose_font() -> str:
    candidates = [
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    raise RuntimeError("No Chinese-capable font found")


FONT_PATH = choose_font()


def make_font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size * SCALE)


F_TITLE = make_font(56)
F_SUB = make_font(28)
F_H = make_font(34)
F_BODY = make_font(24)
F_SMALL = make_font(20)
F_TINY = make_font(17)


img = Image.new("RGB", (W * SCALE, H * SCALE), color("#f6f9fc"))
draw = ImageDraw.Draw(img)


def sc(value: float) -> int:
    return int(round(value * SCALE))


def bbox(x1: float, y1: float, x2: float, y2: float) -> tuple[int, int, int, int]:
    return tuple(map(sc, (x1, y1, x2, y2)))


def rounded(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    radius: float,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(
        bbox(x1, y1, x2, y2),
        radius=sc(radius),
        fill=fill,
        outline=outline,
        width=sc(width),
    )


def put_text(
    x: float,
    y: float,
    content: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int] = color("#102033"),
    anchor: str | None = None,
) -> None:
    draw.text((sc(x), sc(y)), content, font=font, fill=fill, anchor=anchor)


def text_size(content: str, font: ImageFont.FreeTypeFont) -> tuple[float, float]:
    box = draw.textbbox((0, 0), content, font=font)
    return (box[2] - box[0]) / SCALE, (box[3] - box[1]) / SCALE


def wrap_text(content: str, font: ImageFont.FreeTypeFont, max_width: float) -> list[str]:
    lines: list[str] = []
    for paragraph in content.split("\n"):
        if not paragraph:
            lines.append("")
            continue
        current = ""
        for char in paragraph:
            candidate = current + char
            if text_size(candidate, font)[0] <= max_width or not current:
                current = candidate
            else:
                lines.append(current)
                current = char
        if current:
            lines.append(current)
    return lines


def multiline(
    x: float,
    y: float,
    content: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int] = color("#27384a"),
    max_width: float = 400,
    line_gap: float = 8,
) -> float:
    cursor_y = y
    for raw in content.split("\n"):
        prefix = ""
        body = raw
        if raw.startswith("- "):
            prefix = "- "
            body = raw[2:]
        lines = wrap_text(body, font, max_width - (22 if prefix else 0))
        text_x = x
        if prefix:
            put_text(x, cursor_y, prefix, font, fill)
            text_x = x + 22
        for line in lines:
            put_text(text_x, cursor_y, line, font, fill)
            cursor_y += text_size(line, font)[1] + line_gap
        if not lines:
            cursor_y += text_size("A", font)[1] + line_gap
    return cursor_y


def line(points: list[tuple[float, float]], fill: tuple[int, int, int], width: int = 4) -> None:
    draw.line([(sc(x), sc(y)) for x, y in points], fill=fill, width=sc(width), joint="curve")


def arrow(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    fill: tuple[int, int, int],
    width: int = 5,
    head: float = 20,
) -> None:
    line([(x1, y1), (x2, y2)], fill, width)
    angle = math.atan2(y2 - y1, x2 - x1)
    p1 = (x2 - head * math.cos(angle - math.pi / 6), y2 - head * math.sin(angle - math.pi / 6))
    p2 = (x2 - head * math.cos(angle + math.pi / 6), y2 - head * math.sin(angle + math.pi / 6))
    draw.polygon([(sc(x2), sc(y2)), (sc(p1[0]), sc(p1[1])), (sc(p2[0]), sc(p2[1]))], fill=fill)


def dashed(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    fill: tuple[int, int, int],
    width: int = 3,
    dash: float = 18,
    gap: float = 12,
) -> None:
    dx, dy = x2 - x1, y2 - y1
    distance = math.hypot(dx, dy)
    if distance == 0:
        return
    ux, uy = dx / distance, dy / distance
    cursor = 0.0
    while cursor < distance:
        end = min(cursor + dash, distance)
        line([(x1 + ux * cursor, y1 + uy * cursor), (x1 + ux * end, y1 + uy * end)], fill, width)
        cursor += dash + gap


def pill(
    x: float,
    y: float,
    content: str,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
    text_fill: tuple[int, int, int],
    font: ImageFont.FreeTypeFont = F_SMALL,
) -> None:
    width, height = text_size(content, font)
    rounded(x, y, x + width + 28, y + height + 16, 18, fill, outline)
    put_text(x + 14, y + 8, content, font, text_fill)


def draw_background() -> None:
    for yy in range(H * SCALE):
        t = yy / (H * SCALE - 1)
        rgb = (
            int(247 * (1 - t) + 220 * t),
            int(250 * (1 - t) + 238 * t),
            int(252 * (1 - t) + 242 * t),
        )
        draw.line([(0, yy), (W * SCALE, yy)], fill=rgb, width=1)
    for yy in range(sc(220), sc(1320)):
        t = (yy - sc(220)) / sc(1100)
        rgb = (int(231 - 25 * t), int(244 - 36 * t), int(248 - 32 * t))
        draw.line([(sc(550), yy), (sc(1765), yy)], fill=rgb, width=1)


def draw_header() -> None:
    put_text(80, 54, "Gym-Ocean Docking 任务定义与有效完成条件", F_TITLE, color("#0b1f33"))
    put_text(
        84,
        128,
        "AUV 在海流环境中接近漏斗型对接站：沿进近轴对准、控制横向误差，并以低接触速度进入对接区。",
        F_SUB,
        color("#4b5d6f"),
    )
    pill(2010, 58, "代码语义 v3/v4", color("#e9f7ef"), color("#4fb477"), color("#0e5f3a"))
    pill(2010, 112, "terminal benchmark 入口", color("#fff3d7"), color("#e5a936"), color("#7a4b00"))


def draw_left_panel() -> None:
    rounded(70, 190, 520, 1115, 18, color("#ffffff"), color("#d6e0ea"), 2)
    put_text(105, 225, "1. 任务定义", F_H, color("#0b334e"))
    cursor_y = multiline(
        105,
        285,
        "- 目标点：本回合采样的对接坐标。\n"
        "- 目标行为：接近、对准、低速进入对接区。\n"
        "- 站点几何：漏斗、入口半宽、进近方向。\n"
        "- 每步指标：距离、对准、速度、锥角偏差。\n"
        "- 动作：连续 3 维控制输入，经车辆动力学积分成新状态。",
        F_SMALL,
        color("#293846"),
        365,
    )
    put_text(105, max(cursor_y + 30, 635), "观测片段", F_H, color("#0b334e"))
    multiline(
        105,
        max(cursor_y + 90, 695),
        "- vehicle：相对水速度、姿态、角速度。\n"
        "- USBL：距离、方位角、俯仰角、质量。\n"
        "- docking：进近速度、横向速度、锥角偏差、距离。",
        F_BODY,
        color("#293846"),
        365,
    )

    segments = [
        ("vehicle 9D", "#dbeafe"),
        ("current 3D", "#dcfce7"),
        ("USBL 4D", "#fef3c7"),
        ("docking 4D", "#fee2e2"),
        ("FLS/energy 可选", "#ede9fe"),
    ]
    x = 105
    for name, fill in segments:
        width = 78 if "9D" in name else 90 if "可选" in name else 82
        rounded(x, 925, x + width, 979, 10, color(fill), color("#b8c4d2"))
        y = 934
        for line_text in wrap_text(name, F_TINY, width - 12):
            put_text(x + 8, y, line_text, F_TINY, color("#1f2937"))
            y += 18
        x += width + 8
    put_text(105, 1005, "默认 47D；terminal_v2 为 20D", F_SMALL, color("#596b7d"))


def draw_center_diagram() -> None:
    rounded(550, 190, 1765, 1115, 18, color("#f7fbfd"), color("#c9dbe8"), 2)
    put_text(590, 225, "2. 对接几何：从“到点”升级为“沿漏斗入口安全接触”", F_H, color("#0b334e"))

    for gx in range(650, 1680, 120):
        dashed(gx, 250, gx, 1015, color("#d7e6ef"), 1, 8, 14)
    for gy in range(300, 1020, 100):
        dashed(620, gy, 1690, gy, color("#d7e6ef"), 1, 8, 14)

    station_x, station_y = 1500, 640
    cone_poly = [(station_x, station_y), (780, 350), (780, 930)]
    draw.polygon([(sc(x), sc(y)) for x, y in cone_poly], fill=color("#dff4f7"))
    line([(station_x, station_y), (780, 350)], color("#4ab0c5"), 3)
    line([(station_x, station_y), (780, 930)], color("#4ab0c5"), 3)
    line([(780, 350), (780, 930)], color("#a9dce6"), 2)
    pill(805, 330, "approach cone ≤ 30°", color("#e0f7fa"), color("#4ab0c5"), color("#0f6170"))

    arrow(760, station_y, station_x - 50, station_y, color("#0f766e"), 6, 24)
    dashed(740, station_y, 1645, station_y, color("#0f766e"), 2, 16, 12)
    put_text(1055, 600, "approach_direction / 漏斗中轴", F_SMALL, color("#0f5e59"))

    rounded(1540, 525, 1665, 755, 18, color("#334155"), color("#111827"), 2)
    draw.ellipse(bbox(1525, 505, 1680, 560), fill=color("#475569"), outline=color("#111827"), width=sc(2))
    draw.ellipse(bbox(1525, 720, 1680, 775), fill=color("#1f2937"), outline=color("#111827"), width=sc(2))
    funnel = [(1500, 640), (1588, 560), (1588, 720)]
    draw.polygon([(sc(x), sc(y)) for x, y in funnel], fill=color("#f59e0b"), outline=color("#92400e"))
    draw.ellipse(bbox(1485, 598, 1538, 682), fill=color("#fde68a"), outline=color("#92400e"), width=sc(3))
    put_text(1540, 790, "docking station\n漏斗入口", F_SMALL, color("#334155"))

    for radius, ring_color, width in [(100, "#fbbf24", 4), (60, "#ef4444", 3)]:
        draw.ellipse(
            bbox(station_x - radius, station_y - radius, station_x + radius, station_y + radius),
            outline=color(ring_color),
            width=sc(width),
        )
    put_text(1320, 735, "docking_distance ≤ 1m", F_SMALL, color("#92400e"))

    auv_x, auv_y = 930, 735
    body = [
        (auv_x - 80, auv_y + 18),
        (auv_x + 40, auv_y + 26),
        (auv_x + 88, auv_y),
        (auv_x + 40, auv_y - 26),
        (auv_x - 80, auv_y - 18),
    ]
    draw.polygon([(sc(x), sc(y)) for x, y in body], fill=color("#2563eb"), outline=color("#0f2e73"))
    draw.polygon(
        [(sc(auv_x + 88), sc(auv_y)), (sc(auv_x + 40), sc(auv_y - 26)), (sc(auv_x + 40), sc(auv_y + 26))],
        fill=color("#60a5fa"),
        outline=color("#0f2e73"),
    )
    line([(auv_x - 30, auv_y - 22), (auv_x - 70, auv_y - 55)], color("#0f2e73"), 4)
    line([(auv_x - 30, auv_y + 22), (auv_x - 70, auv_y + 55)], color("#0f2e73"), 4)
    put_text(840, 785, "AUV 当前位姿", F_SMALL, color("#0f2e73"))

    arrow(auv_x + 80, auv_y, station_x - 110, station_y, color("#ef7d00"), 5, 22)
    arrow(auv_x + 70, auv_y - 5, auv_x + 230, auv_y - 95, color("#7c3aed"), 4, 18)
    put_text(1050, 725, "到对接点方向", F_SMALL, color("#b45309"))
    put_text(1030, 650, "entry_angle α", F_SMALL, color("#6d28d9"))
    for radius in [48, 49, 50]:
        draw.arc(bbox(auv_x + 40 - radius, auv_y - radius, auv_x + 40 + radius, auv_y + radius), -31, 0, fill=color("#7c3aed"), width=sc(2))

    line([(auv_x, auv_y), (auv_x, station_y)], color("#ef4444"), 3)
    put_text(770, 680, "lateral_distance\n横向偏移", F_SMALL, color("#991b1b"))
    dashed(auv_x, station_y, station_x, station_y, color("#64748b"), 3, 14, 10)
    put_text(1120, 665, "along_distance", F_SMALL, color("#475569"))
    arrow(auv_x - 45, auv_y + 70, auv_x + 100, auv_y + 30, color("#16a34a"), 5, 20)
    put_text(770, 835, "contact_speed = |world velocity|\n安全阈值 0.3 m/s", F_SMALL, color("#166534"))

    segments = [
        (760, 1000, "approach", "距离远，追中轴"),
        (1000, 1250, "alignment", "进入 3d 内，姿态收敛"),
        (1250, 1500, "docking", "进入 1.5d 内，低速接触"),
    ]
    for x1, x2, name, desc in segments:
        rounded(x1, 965, x2 - 10, 1019, 12, color("#f1f5f9"), color("#cbd5e1"))
        put_text(x1 + 12, 973, name, F_SMALL, color("#0f172a"))
        put_text(x1 + 12, 995, desc, F_TINY, color("#64748b"))
    arrow(735, 992, 1515, 992, color("#475569"), 3, 16)


def draw_right_panel() -> None:
    rounded(1795, 190, 2330, 1115, 18, color("#ffffff"), color("#d6e0ea"), 2)
    put_text(1830, 225, "3. 怎样才算有效完成", F_H, color("#0b334e"))
    put_text(1830, 282, "当前代码的成功硬条件", F_BODY, color("#334155"))

    conditions = [
        ("A", "距离进入对接区", "docking_distance ≤ 1.0 m", "#dcfce7"),
        ("B", "姿态对准目标点", "alignment_error ≤ 10°", "#dbeafe"),
        ("C", "软接触速度安全", "contact_speed ≤ 0.3 m/s", "#fef3c7"),
    ]
    y = 330
    for letter, title, desc, fill in conditions:
        rounded(1830, y, 2290, y + 105, 16, color(fill), color("#b6c5d5"))
        draw.ellipse(bbox(1850, y + 25, 1900, y + 75), fill=color("#0f766e"))
        put_text(1867, y + 35, letter, F_BODY, color("#ffffff"))
        put_text(1920, y + 22, title, F_BODY, color("#0f172a"))
        put_text(1920, y + 58, desc, F_SMALL, color("#334155"))
        y += 125

    put_text(1830, 725, "失败 / 截断条件", F_BODY, color("#334155"))
    multiline(
        1830,
        780,
        "- 超速接触：CONTACT_OVERSPEED。\n"
        "- 超过任务边界：OUT_OF_BOUNDS。\n"
        "- 障碍物 / 海底 / 边界碰撞。\n"
        "- 步数超限或姿态守卫触发。",
        F_SMALL,
        color("#293846"),
        440,
    )

    rounded(1830, 940, 2290, 1090, 16, color("#fff1f2"), color("#fb7185"), 2)
    put_text(1855, 965, "研究提示", F_BODY, color("#9f1239"))
    multiline(
        1855,
        1000,
        "若目标是“真实漏斗对接”，建议把锥角 ≤ 30°、漏斗质量 > 0 纳入 success，或单独记录漏斗成功指标。",
        F_TINY,
        color("#7f1d1d"),
        395,
        5,
    )


def draw_bottom_panel() -> None:
    rounded(70, 1145, 2330, 1425, 18, color("#ffffff"), color("#d6e0ea"), 2)
    put_text(105, 1185, "4. 一个 episode 内部怎样流动", F_H, color("#0b334e"))
    steps = [
        ("reset", "采样 docking_position\n和 approach_direction"),
        ("出生", "按难度放置 AUV\nterminal / easy\nmedium / hard"),
        ("step", "动作 → 动力学积分\n海流/碰撞更新"),
        ("几何状态", "distance / alignment\ncone / speed\nentry_angle"),
        ("reward", "距离、对准、速度\n走廊、接触质量"),
        ("done/info", "success / overspeed\ncollision / timeout"),
    ]
    x = 110
    for i, (name, desc) in enumerate(steps):
        rounded(x, 1250, x + 310, 1355, 16, color("#f8fafc"), color("#cbd5e1"))
        put_text(x + 20, 1266, name, F_BODY, color("#0f172a"))
        multiline(x + 20, 1302, desc, F_TINY, color("#475569"), 260, 4)
        if i < len(steps) - 1:
            arrow(x + 315, 1302, x + 370, 1302, color("#64748b"), 3, 14)
        x += 370

    put_text(
        80,
        1450,
        "基于 gym_ocean/envs/docking/env.py 与 rewards.py；当前 success = distance + alignment + contact_speed，漏斗质量主要进入 reward。",
        F_SMALL,
        color("#64748b"),
    )
    put_text(1960, 1450, "Gym-Ocean / Docking Research Map", F_SMALL, color("#64748b"))


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    draw_background()
    draw_header()
    draw_left_panel()
    draw_center_diagram()
    draw_right_panel()
    draw_bottom_panel()
    output = img.resize((W, H), Image.Resampling.LANCZOS)
    output = output.filter(ImageFilter.UnsharpMask(radius=1, percent=110, threshold=3))
    output.save(OUT_PATH, quality=95)
    print(OUT_PATH)


if __name__ == "__main__":
    main()
