"""Примитивы DXF, основные надписи, размеры и параметры листов."""

import numpy as np

from .profiles import add_profile_layers, style_sheet_camber
from .render import render_stage2_dxf

SHEET_W, SHEET_H = 1189, 841
SECTION_X = (225, 602, 968)
VELOCITY_SCALE = 1 / 4
SHEET_LAYERS = {
    "FRAME": (7, 35),
    "GRID": (8, 18),
    "CIRCLES": (4, 18),
    "AXIS": (8, 13),
    "CHORD": (8, 18),
    "DIM": (7, 18),
    "TEXT": (7, 25),
    "C": (5, 25),
    "W": (30, 25),
    "U": (3, 25),
}


class TurbineSheet:
    def __init__(self):
        import ezdxf

        self.doc = ezdxf.new("R2010", units=ezdxf.units.MM)
        self.doc.header["$MEASUREMENT"] = 1
        self.doc.styles.get("Standard").dxf.font = "arial.ttf"
        for name, (color, weight) in SHEET_LAYERS.items():
            self.doc.layers.new(name, dxfattribs={"color": color, "lineweight": weight})
        add_profile_layers(self.doc)
        self.msp = self.doc.modelspace()

    def line(self, start, end, layer="DIM"):
        if np.linalg.norm(np.asarray(start) - end) > 1e-7:
            self.msp.add_line(start, end, dxfattribs={"layer": layer})

    def poly(self, points, layer, closed=False):
        self.msp.add_lwpolyline(points, close=closed, dxfattribs={"layer": layer})

    def circle(self, center, radius, layer="CIRCLES"):
        self.msp.add_circle(center, radius, dxfattribs={"layer": layer})

    def text(self, value, at, height=2.8, *, align="left", layer="TEXT", rotation=0):
        from ezdxf.enums import TextEntityAlignment

        alignment = {
            "left": TextEntityAlignment.LEFT,
            "center": TextEntityAlignment.CENTER,
            "right": TextEntityAlignment.RIGHT,
        }[align]
        self.msp.add_text(
            value, dxfattribs={"layer": layer, "height": height, "rotation": rotation}
        ).set_placement(at, align=alignment)

    def arrowhead(self, tip, direction, layer, size, filled):
        normal = np.array([-direction[1], direction[0]])
        base = tip - size * direction
        spread = 0.18 if filled else 0.30
        corners = base + np.array([-1, 1])[:, None] * spread * size * normal
        if filled:
            self.msp.add_solid([tip, *corners], dxfattribs={"layer": layer})
        else:
            for corner in corners:
                self.line(tip, corner, layer)

    def arrow(self, start, end, layer="DIM", size=2.5, both=False, filled=False):
        self.line(start, end, layer)
        delta = np.asarray(end) - start
        length = np.linalg.norm(delta)
        if length <= 1e-7:
            return
        direction = delta / length
        size = min(size, 0.34 * length)
        self.arrowhead(end, direction, layer, size, filled)
        if both:
            self.arrowhead(start, -direction, layer, size, filled)

    def dimension(self, a, b, offset, label):
        a, b, offset = map(np.asarray, (a, b, offset))
        extension = offset / np.linalg.norm(offset)
        for point in (a, b):
            self.line(point + extension * 0.8, point + offset + extension * 1.5)
        self.arrow(a + offset, b + offset, both=True, filled=True)
        delta = b - a
        angle = np.degrees(np.arctan2(delta[1], delta[0]))
        rotation = (angle + 90) % 180 - 90
        if np.isclose(rotation, -90):
            rotation = 90
        normal = np.array([-np.sin(np.radians(rotation)), np.cos(np.radians(rotation))])
        self.text(label, (a + b) / 2 + offset + 1.6 * normal, 3.1, align="center", rotation=rotation)

    def leader(self, point, elbow, label, side):
        elbow = np.asarray(elbow)
        self.arrow(elbow, point, size=2.2, filled=True)
        self.line(elbow, elbow + [side * (2.3 * len(label) + 2), 0])
        self.text(label, elbow + [side * 1.4, 1.2], 3.1, align="left" if side == 1 else "right")

    def angle(self, center, radius, vector, reference, *, layer="DIM"):
        """Размерная дуга между окружным направлением и заданным лучом."""
        end = np.arctan2(vector[1], vector[0])
        sweep = (end - reference + np.pi) % (2 * np.pi) - np.pi
        start, stop = sorted((reference, reference + sweep))
        ends = np.array([start, stop])
        points = center + radius * np.c_[np.cos(ends), np.sin(ends)]
        tangents = np.c_[-np.sin(ends), np.cos(ends)]
        if abs(sweep) > 1e-5:
            self.msp.add_arc(center, radius, *np.degrees(ends), dxfattribs={"layer": layer})
            size = min(2, 0.3 * radius * abs(sweep))
            self.arrowhead(points[0], -tangents[0], layer, size, True)
            self.arrowhead(points[1], tangents[1], layer, size, True)
        middle = reference + sweep / 2
        return center + radius * np.array([np.cos(middle), np.sin(middle)]), abs(np.degrees(sweep))


def mm(value, precision=2):
    formatted = f"{value:.{precision}f}"
    return formatted.rstrip("0").rstrip(".").replace(".", ",") if precision else formatted


def make_frame(sheet, SHEET_W=1189, SHEET_H=841):
    x0, x1, y0, y1 = 20, SHEET_W - 5, 5, SHEET_H - 5
    sheet.poly(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), "FRAME", True)
    for i, x in enumerate(np.linspace(0, SHEET_W, 9)[1:-1], 1):
        for y, edge, label_y in ((y0, 0, 1), (y1, SHEET_H, y1 + 1)):
            if i % 2:
                sheet.text(str(5 - (i + 1) // 2), (x, label_y), 2.4, align="center")
            else:
                sheet.line((x, y), (x, edge), "GRID")
    for i, y in enumerate(np.linspace(0, SHEET_H, 9)[1:-1], 1):
        for x, edge, label_x in ((x0, 15, 17.5), (x1, SHEET_W, x1 + 2.5)):
            if i % 2:
                zone_y = 152 if i == 1 and x == x0 else y
                sheet.text("ABCD"[(i - 1) // 2], (label_x, zone_y), 2.4, align="center")
            else:
                sheet.line((x, y), (edge, y), "GRID")

    # Дополнительные графы вдоль левого края.
    for y, labels in (
        (
            y0,
            (
                ("Инв. № подл.", 25),
                ("Подп. и дата", 35),
                ("Взам. инв. №", 25),
                ("Инв. № дубл.", 25),
                ("Подп. и дата", 35),
            ),
        ),
        (171, (("Справ. №", 60), ("Перв. примен.", 60))),
    ):
        top = y + sum(length for _, length in labels)
        sheet.poly(((8, y), (x0, y), (x0, top), (8, top)), "GRID", True)
        sheet.line((13, y), (13, top), "GRID")
        for label, length in labels:
            sheet.text(label, (12, y + length / 2), 1.9, align="center", rotation=90)
            y += length
            sheet.line((8, y), (x0, y), "GRID")


def draw_title_block(
    sheet,
    scales=None,
    channel_scale=None,
    *,
    SHEET_W=1189,
    title=("Профилирование 2-й", "ступени турбины"),
    number=1,
    scale="см. лист",
    paper="А0",
):
    x, y = SHEET_W - 190, 5
    sheet.poly(((x, y), (x + 185, y), (x + 185, y + 55), (x, y + 55)), "FRAME", True)
    for dy in range(5, 55, 5):
        sheet.line((x, y + dy), (x + 65, y + dy), "GRID")
    for dx in (7, 17, 40, 55, 65):
        sheet.line((x + dx, y + (35 if dx == 7 else 0)), (x + dx, y + 55), "GRID")
    sheet.line((x + 65, y + 40), (x + 185, y + 40), "FRAME")
    sheet.line((x + 65, y + 15), (x + 185, y + 15), "GRID")
    sheet.line((x + 135, y), (x + 135, y + 40), "FRAME")
    sheet.line((x + 135, y + 20), (x + 185, y + 20), "GRID")
    sheet.line((x + 135, y + 35), (x + 185, y + 35), "GRID")
    for dx in (150, 167):
        sheet.line((x + dx, y + 20), (x + dx, y + 40), "GRID")
    for dx in (140, 145):
        sheet.line((x + dx, y + 20), (x + dx, y + 35), "GRID")
    sheet.line((x + 155, y + 15), (x + 155, y + 20), "GRID")
    for dx, label in ((0.7, "Изм."), (7.5, "Лист"), (18, "№ докум."), (42, "Подп."), (55.7, "Дата")):
        sheet.text(label, (x + dx, y + 31.2), 2.3)
    for dy, label in zip(
        range(26, 0, -5), ("Разраб.", "Пров.", "Т. контр.", "Нач. отд.", "Н. контр.", "Утв.")
    ):
        sheet.text(label, (x + 0.7, y + dy), 2.3)
    for dx, dy, text in (
        (142.5, 36, "Лит."),
        (158.5, 36, "Масса"),
        (176, 36, "Масштаб"),
        (141, 16, "Лист"),
        (152, 16, str(number)),
        (161, 16, "Листов"),
        (178, 16, "4"),
    ):
        sheet.text(text, (x + dx, y + dy), 2.3, align="center")
    sheet.text("Курсовой проект", (x + 125, y + 45.5), 4.6, align="center")
    sheet.text(title[0], (x + 100, y + 32.5), 4.0, align="center")
    sheet.text(title[1], (x + 100, y + 24.5), 4.0, align="center")
    sheet.text("Копировал", (x + 94, 1), 2.3)
    sheet.text("Формат " + paper, (x + 141, 1), 2.3)
    sheet.text(scale, (x + 176, y + 26), 2.5, align="center")
    sheet.text(f"ТВД.02.0{number}", (x + 100, y + 5), 4, align="center")
    if scales is None:
        return
    for i, label in enumerate(
        (
            "1) Масштаб профилей рабочих",
            f"лопаток ({scale_label(scales['РК2'])})",
            "2) Масштаб профилей сопловых",
            f"лопаток ({scale_label(scales['СА2'])})",
            "3) Скорости (1 мм = 4 м/с)",
            f"4) Приведённые каналы ({scale_label(channel_scale)})",
        )
    ):
        sheet.text(label, (x + 14, 131 - 9.5 * i), 4.8)


def sheet_scale(width, height, max_width, max_height):
    return next(
        scale
        for scale in (10, 8, 5, 4, 2.5, 2, 1, 0.5)
        if width * scale <= max_width and height * scale <= max_height
    )


def scale_label(scale):
    return f"{scale:g}:1" if scale >= 1 else f"1:{1 / scale:g}"


# Комплект курсового проекта. Размеры на бумаге и в DXF в мм.
def sheet_base(w, h, title, number, scale, paper=None):
    from ezdxf.fonts import fonts

    s = TurbineSheet()
    preferred = "AsconComplexGOST-Italic.ttf"
    s.doc.styles.get("Standard").dxf.font = (
        preferred if fonts.font_manager.has_font(preferred) else "DejaVuSans-Oblique.ttf"
    )
    s.doc.linetypes.new("CENTER_LINE", dxfattribs={"pattern": [13.0, 8.0, -2.0, 1.0, -2.0]})
    s.doc.layers.get("AXIS").dxf.linetype = "CENTER_LINE"
    for name, lw in [("SECTION", 60), ("HATCH", 15), ("BLADES", 40), ("HOLES", 45), ("CASING", 45)]:
        s.doc.layers.new(name, dxfattribs={"lineweight": lw})
    for layer in s.doc.layers:
        layer.dxf.color = 7
    make_frame(s, w, h)
    draw_title_block(
        s, SHEET_W=w, title=title, number=number, scale=scale, paper=paper or ("А1" if h == 594 else "А0")
    )
    s.doc.set_modelspace_vport(h + 12, (w / 2, h / 2))
    s.size = w, h
    return s


def finish_sheet(output, s, stem):
    w, h = s.size
    for t in s.msp.query("TEXT"):
        t.dxf.width = 1.12 if s.doc.styles.get("Standard").dxf.font.startswith("Ascon") else 0.76
    filename = output.dxf / (stem + ".dxf")
    s.doc.saveas(filename)
    render_stage2_dxf(filename, output.pdf / (stem + ".pdf"), output.jpeg / (stem + ".jpeg"), 65, w, h)


def label(s, x, y, t, h=5):
    s.text(t, (x, y), h, align="center")


def grid_table(s, x, y, data, widths, dy=9, ht=3.5):
    xx = x + np.r_[0, np.cumsum(widths)]
    for v in xx:
        s.line((v, y), (v, y - len(data) * dy), "GRID")
    for j in range(len(data) + 1):
        s.line((x, y - dy * j), (xx[-1], y - dy * j), "FRAME" if j in [0, 1, len(data)] else "GRID")
    for j, row in enumerate(data):
        for k, t in enumerate(row):
            label(s, (xx[k] + xx[k + 1]) / 2, y - (j + 0.5) * dy - ht / 2, str(t), ht)


def hatched(s, vertices, spacing=3.4, sign=1, layer="SECTION"):
    """Параллельные штрихи обрезаны по границе разреза."""
    xy = np.asarray(vertices)
    s.poly(xy, layer, True)
    p, q = xy, np.roll(xy, -1, axis=0)
    a = p[:, 1] - sign * p[:, 0]
    b = np.roll(a, -1)
    for c in np.arange(a.min() + spacing, a.max(), spacing * np.sqrt(2)):
        use = (a <= c) ^ (b <= c)
        pts = p[use] + (q - p)[use] * ((c - a[use]) / (b - a)[use])[:, None]
        pts = pts[pts[:, 0].argsort()]
        for u, v in zip(pts[::2], pts[1::2]):
            s.line(u, v, "HATCH")


def polar(o, r, t):
    return o + np.stack([r * np.cos(t), r * np.sin(t)], axis=-1)


# Отдельные листы в натуральную величину. Координаты модели указаны в мм.
UNIT_SHEETS = {
    1: ("01_stage2_A0", 1189, 841, "А0", ("Профилирование 2-й", "ступени турбины")),
    2: ("02_blisk_A2", 594, 420, "А2", ("Блиск РК2", "Сечения пера")),
    3: ("03_longitudinal_A2", 594, 420, "А2", ("Турбина", "Продольный разрез")),
    4: ("04_transverse_A3", 297, 420, "А3", ("Турбина", "Поперечные разрезы")),
}


def unit_frame(number):
    stem, w, h, paper, title = UNIT_SHEETS[number]
    s = sheet_base(w, h, title, number, "1:1", paper)
    if number in (1, 2):
        style_sheet_camber(s.doc, full_size=True)
    s.doc.header["$INSUNITS"] = 4
    s.doc.header["$LUNITS"] = 2
    s.doc.header["$DIMSCALE"] = 1.0
    s.doc.header["$DIMLFAC"] = 1.0
    s.doc.layers.new("CHECK_1TO1", dxfattribs={"lineweight": 30})
    # Независимая контрольная линейка для печати без подгонки к полям.
    x, y = (31, 24) if number != 4 else (32, 26)
    length = 50 if number == 4 else 100
    s.line((x, y), (x + length, y), "CHECK_1TO1")
    for j in range(0, length + 1, 10):
        s.line((x + j, y), (x + j, y + (4 if j % 50 == 0 else 2)), "CHECK_1TO1")
    label(s, x + length / 2, y + 7, f"Контроль печати   {length} мм", 3.0)
    label(s, x + length / 2, y - 8, "Масштаб 1:1", 3.0)
    for layer in ("SUCTION", "PRESSURE", "NEIGHBOR_SUCTION", "NEIGHBOR_PRESSURE", "CIRCLES", "CHORD", "AXIS"):
        s.doc.layers.get(layer).dxf.lineweight = 18 if "SUCTION" in layer or "PRESSURE" in layer else 13
    return s
