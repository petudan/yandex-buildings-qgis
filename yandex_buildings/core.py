# -*- coding: utf-8 -*-
"""
Ядро обработки: математика тайлов Яндекса, построение маски зданий,
извлечение полигонов. Не зависит от QGIS — можно тестировать отдельно.

Оптимизация памяти по сравнению с прототипом:
  - большое RGB-изображение не склеивается вообще;
  - маска строится по каждому тайлу сразу после загрузки, RGB тут же
    освобождается; в памяти живет только одноканальная маска (1 байт
    на пиксель вместо ~7 у прототипа);
  - тайлы не сохраняются на диск.

Проекция: тайлы Яндекса лежат в эллиптическом Меркаторе (EPSG:3395),
поэтому и координаты результата считаются в EPSG:3395 (в прототипе
они ошибочно подписывались как EPSG:3857).
"""

import math

import numpy as np
import cv2

TILE_SIZE = 256
E = 0.0818191908426          # эксцентриситет WGS-84
ORIGIN_SHIFT = 20037508.342789244  # pi * 6378137

# Цвета зданий на карте Яндекса (RGB). Диапазоны можно править в диалоге.
DEFAULT_LOWER = (230, 225, 220)          # жилые (теплый бежевый)
DEFAULT_UPPER = (238, 233, 228)

DEFAULT_CLASSES = [
    # (название, список диапазонов [(lower, upper), ...]);
    # у класса может быть несколько диапазонов
    ("Жилые", [((230, 225, 220), (238, 233, 228))]),
    # нежилые: обычные серые крыши (стена ~211) и крыши промышленных
    # зданий (239,239,237). Верх первого диапазона — 232: стена
    # промышленного здания (233,233,231) крышей не считается
    # (у серых крыш синий канал не меньше красного, у стены — меньше,
    # поэтому полоса 233–234 допускается только с синим от 233)
    ("Нежилые", [((225, 225, 226), (232, 232, 234)),
                 ((233, 233, 233), (234, 234, 236)),
                 ((237, 237, 235), (241, 241, 239))]),
    ("Общественные", [((228, 218, 200), (240, 230, 218))]),
    ("Учебные", [((209, 206, 222), (219, 216, 232))]),       # сиреневый
    ("Медицинские", [((246, 217, 225), (255, 227, 235))]),   # розовый
    # почти белый теплый; верх по B=241 отсекает подложку промзон
    ("Культурные", [((242, 241, 234), (248, 247, 241))]),
]

# Значение в маске классов для пикселей подписей/иконок/текста.
# По этим пикселям разрешено «заращивать» вырезы в зданиях.
LABEL_ID = 250
# Подписи и значки — мелкие пятна. Сплошные области крупнее этого
# (газоны, дороги, подложки территорий) подписью не считаются, даже
# если подходят по цвету. Значок на зуме 21 — около 900 пикселей.
LABEL_MAX_AREA = 3000

# Крыши у Яндекса немного прозрачные (~90%): сквозь крышу просвечивает
# ~10% цвета земли под ней. Над газоном жилая крыша (234,229,224)
# становится (231,231,219), над дорожкой общественная (232,225,213) —
# (227,220,209), и такие участки выпадали из диапазона категории.
# Для каждой категории добавляются «просвечивающие» варианты цвета:
# сдвиг = 10% от разницы между землей и обычным фоном.
ROOF_BLEED = 0.10
REF_BACKGROUND = (252, 252, 247)
BLEED_GROUNDS = [
    (220, 248, 197),   # светлый газон
    (212, 242, 187),   # газон
    (244, 243, 246),   # двор / территория
    (241, 241, 241),   # асфальт
    (246, 246, 242),   # подложка промзоны
    # Темно-серую дорожку (200,200,200) не берем: она сдвигает цвет крыши
    # на -5 по всем каналам, а у светлых серых крыш именно так выглядит
    # стена (промышленная крыша 239 — стена 233). Дорожки и дороги под
    # крышей закрывает правило узких щелей
    (250, 245, 235),   # теплый фон
]

# Пиксели стен (псевдо-3D бока зданий). Участвуют только в лечении
# вырезов через выпуклую оболочку, но не в морфологическом заращивании,
# чтобы корпуса, разделенные полосой стены, не склеивались.
WALL_ID = 249

# Флаг в маске просвечивания (bleed_mask): пиксель точно цвета земли
# (фон карты, подложки, газоны — REF_BACKGROUND и BLEED_GROUNDS). Номера
# классов в bleed_mask не больше 127, поэтому флаг с ними не путается.
GROUND_FLAG = 128
# Пиксель почти цвета земли (в допуске ±2), но не точно: белая линия
# пешеходной дорожки поверх крыши (полупрозрачный белый на сером дает,
# например, 245,245,246 — рядом с цветом двора 244,243,246). Настоящая
# земля между домами — точного цвета. Флаг GROUND_FLAG | 1: у пикселей
# земли номера класса в bleed_mask нет, поэтому значение однозначно.
LINE_FLAG = GROUND_FLAG | 1


# ----------------------------------------------------------------------
# Математика тайлов (эллиптический Меркатор Яндекса)
# ----------------------------------------------------------------------

def latlon_to_global_pixels(lat_deg, lon_deg, zoom):
    """Широта/долгота (WGS-84) -> глобальные пиксельные координаты сетки Яндекса."""
    map_size = TILE_SIZE * (2 ** zoom)
    rho = map_size / 2.0
    beta = math.radians(lat_deg)
    s = math.sin(beta)
    phi = (1 - E * s) / (1 + E * s)
    theta = math.tan(math.pi / 4 + beta / 2) * math.pow(phi, E / 2)
    x = rho * (1 + lon_deg / 180.0)
    y = rho * (1 - math.log(theta) / math.pi)
    return x, y


def tile_range(lat_min, lat_max, lon_min, lon_max, zoom):
    """Диапазон тайлов, покрывающий bbox. Возвращает (x_min, x_max, y_min, y_max)."""
    x1, y1 = latlon_to_global_pixels(lat_max, lon_min, zoom)  # верхний левый
    x2, y2 = latlon_to_global_pixels(lat_min, lon_max, zoom)  # нижний правый
    tx_min = int(min(x1, x2) // TILE_SIZE)
    tx_max = int(max(x1, x2) // TILE_SIZE)
    ty_min = int(min(y1, y2) // TILE_SIZE)
    ty_max = int(max(y1, y2) // TILE_SIZE)
    return tx_min, tx_max, ty_min, ty_max


def pixel_to_merc(x_pix, y_pix, tx_origin, ty_origin, zoom):
    """Пиксель склейки -> метры EPSG:3395."""
    map_size = TILE_SIZE * (2 ** zoom)
    x_global = tx_origin * TILE_SIZE + float(x_pix)
    y_global = ty_origin * TILE_SIZE + float(y_pix)
    x_m = x_global / map_size * 2 * ORIGIN_SHIFT - ORIGIN_SHIFT
    y_m = ORIGIN_SHIFT - y_global / map_size * 2 * ORIGIN_SHIFT
    return [x_m, y_m]


def ground_resolution(lat_deg, zoom):
    """Метров земли на один пиксель тайла на данной широте."""
    proj_res = 2 * ORIGIN_SHIFT / (TILE_SIZE * 2 ** zoom)
    phi = math.radians(lat_deg)
    k = math.cos(phi) / math.sqrt(1 - (E ** 2) * math.sin(phi) ** 2)
    return proj_res * k


def merc_y_to_lat(y_m):
    """Северная координата EPSG:3395 (метры) -> широта в градусах."""
    t = math.exp(-y_m / 6378137.0)
    phi = math.pi / 2 - 2 * math.atan(t)
    for _ in range(8):
        s = E * math.sin(phi)
        phi = math.pi / 2 - 2 * math.atan(t * ((1 - s) / (1 + s)) ** (E / 2))
    return math.degrees(phi)


def shift_to_ground_m(shift_px, ring, zoom):
    """Сдвиг в пикселях тайла -> метры на земле (а не единицы проекции:
    на широте 57° метр проекции — это около 0,55 м на земле)."""
    if not shift_px:
        return 0.0
    y = sum(p[1] for p in ring) / len(ring)
    return round(shift_px * ground_resolution(merc_y_to_lat(y), zoom), 2)


def estimate(lat_min, lat_max, lon_min, lon_max, zoom):
    """Оценка объема работы: (число тайлов, пиковая память в МБ)."""
    tx_min, tx_max, ty_min, ty_max = tile_range(lat_min, lat_max, lon_min, lon_max, zoom)
    nx = tx_max - tx_min + 1
    ny = ty_max - ty_min + 1
    tiles = nx * ny
    # в пике обработки около 6 байт на пиксель области: маска классов,
    # маска «просвечивающих» крыш и 3-4 рабочие маски категории
    mask_mb = 6 * tiles * TILE_SIZE * TILE_SIZE / 1024.0 / 1024.0
    return tiles, mask_mb


class Cancelled(Exception):
    """Обработка прервана пользователем."""


def _tick(cancel_cb, i=0, every=1):
    """Проверка отмены: в длинных циклах — раз в every итераций."""
    if cancel_cb is not None and i % every == 0 and cancel_cb():
        raise Cancelled()


class IdMask:
    """
    Маска «пиксели с номером value» поверх общей маски номеров, без
    отдельного массива на всю область: при обращении к куску [y0:y1, x0:x1]
    этот кусок считается на лету (0/255). Подписи и стены нужны на всем
    протяжении обработки, а хранить их отдельно — 2 байта на пиксель.
    """

    def __init__(self, src, value):
        self.src, self.value = src, value
        self.shape = src.shape

    def __getitem__(self, key):
        part = _eq_u8(np.asarray(self.src[key]), self.value)
        part *= np.uint8(255)
        return part

    def full(self):
        return self[:, :]


def _full(mask):
    """Настоящий массив из IdMask или сам массив."""
    return mask.full() if isinstance(mask, IdMask) else mask


def _eq_u8(a, value):
    """(a == value) сразу в однобайтовый массив 0/1 — без промежуточного
    булева массива и его копии (экономит 2 байта на пиксель области)."""
    out = np.empty(a.shape, np.uint8)
    np.equal(a, value, out=out.view(np.bool_))
    return out


def _strip_morph(m, op, kernel, iterations=1, allowed=None, rows=1024):
    """
    Морфология на месте, полосами по rows строк с запасом по краям —
    без временных масок на всю область (OpenCV для открытия/закрытия
    заводит промежуточный массив размером с картинку).

    allowed задан — результат ограничивается: m | (результат & allowed),
    то есть добавлять пиксели можно только там, где allowed.
    """
    H = m.shape[0]
    mg = (max(kernel.shape) // 2 + 1) * iterations * 2
    prev_tail = None        # исходные строки над текущей полосой
    for r0 in range(0, H, rows):
        r1 = min(r0 + rows, H)
        a0, a1 = max(r0 - mg, 0), min(r1 + mg, H)
        strip = m[a0:a1].copy()
        if prev_tail is not None:
            strip[:r0 - a0] = prev_tail   # верх полосы уже перезаписан
        t0 = max(r1 - mg, 0)
        prev_tail = m[t0:r1].copy()
        orig = strip[r0 - a0:r1 - a0].copy() if allowed is not None else None
        cv2.morphologyEx(strip, op, kernel, dst=strip, iterations=iterations)
        res = strip[r0 - a0:r1 - a0]
        if allowed is not None:
            cv2.bitwise_and(res, allowed[r0:r1], dst=res)
            cv2.bitwise_or(res, orig, dst=res)
        m[r0:r1] = res
    return m


def wall_runs(wall, lim, chunk=1024, wall_id=None):
    """
    Вертикальные полосы стены длиной не больше lim — кандидаты в уступы
    для fill_terraces: массивы (столбец, начало, конец не включительно).
    Полосы не зависят от категории, поэтому MaskBuilder считает их один
    раз на область, а не для каждой категории заново.

    Обрабатывается полосами по chunk столбцов в однобайтовых массивах —
    временная память маленькая при любом размере области.
    """
    H, W = wall.shape
    g, t = _TERRACE_G, _TERRACE_T
    out_r, out_s, out_e = [], [], []
    for x0 in range(0, W, chunk):
        x1 = min(x0 + chunk, W)
        # столбцы полосы становятся строками; рамка из нулей по краям
        wt = np.zeros((x1 - x0, H + 2), dtype=np.int8)
        # wall_id задан — wall это маска номеров классов, стена выделяется
        # по полосе, а не по всей области сразу
        csum = None
        if wall_id is not None:
            # Подписи поверх полосы стены (название школы на стене уступа)
            # прерывали полосу, и уступ под текстом не заливался — в крыше
            # оставалась дыра. Поэтому полоса — стена вместе с подписями,
            # но стены в ней должно быть не меньше четверти (полосы из
            # одних подписей вливает absorb_labels по своим правилам)
            sub = wall[:, x0:x1]
            wcol = sub == wall_id
            csum = np.zeros((x1 - x0, H + 1),
                            dtype=np.int16 if H < 32000 else np.int32)
            np.cumsum(wcol.T, axis=1, out=csum[:, 1:])
            wcol |= sub == LABEL_ID
            # сглаженные края букв на сиреневой стене попадают в цвет
            # серых крыш — одиночные пиксели «чужой» крыши; такие разрывы
            # полосы (до 3 px) затягиваются. Разрывы из фона — нет: между
            # стеной высокого дома и крышей соседа часто 1-3 px фона, и
            # их затягивание склеивало отдельные дома
            roofish = (sub != 0).T
            del sub
        else:
            wcol = wall[:, x0:x1]
        wt[:, 1:-1] = wcol.T
        del wcol
        if csum is not None:
            u = wt.view(np.uint8)
            closed = cv2.morphologyEx(u, cv2.MORPH_CLOSE,
                                      np.ones((1, 5), np.uint8))
            closed[:, 0] = 0      # рамка из нулей — после морфологии
            closed[:, -1] = 0
            closed[:, 1:-1] &= roofish.view(np.uint8)
            del roofish
            u |= closed
            del closed
        d = wt[:, 1:] - wt[:, :-1]          # int8, без перевода в int64
        del wt
        rs, cs = np.nonzero(d == 1)         # начало полосы стены
        _, ce = np.nonzero(d == -1)         # конец (не включительно)
        del d
        if len(cs) == 0:
            continue
        ok = ((ce - cs) <= lim) & (cs > g + t) & (ce < H - g - t)
        if csum is not None:
            n_wall = csum[rs, ce].astype(np.int32) - csum[rs, cs]
            ok &= 4 * n_wall >= (ce - cs)
            del csum
            # Подпись может быть внутри полосы, но не у ее концов: светлую
            # землю между стеной дома и крышей соседа иногда принимает за
            # ореол подписи, и через нее склеивались отдельные дома. Полоса
            # с подписями должна кончаться стеной (3 px подряд). Начинаться
            # она может и подписью (стена или подпись, но не затянутые
            # пиксели крыши): верх полосы примыкает к крыше, а между крышей
            # и ее собственной стеной земли не бывает (подпись на верхней
            # кромке стены уступа оставляла в крыше дыру)
            mixed = ok & (n_wall < (ce - cs))
            cols = rs + x0
            for k in range(3):
                tv = wall[np.minimum(cs + k, H - 1), cols]
                top = (tv == wall_id) | (tv == LABEL_ID)
                bot = wall[np.maximum(ce - 1 - k, 0), cols] == wall_id
                ok &= ~mixed | (top & bot)
        out_r.append((rs[ok] + x0).astype(np.int32))
        out_s.append(cs[ok].astype(np.int32))
        out_e.append(ce[ok].astype(np.int32))
    if not out_r:
        e = np.zeros(0, np.int32)
        return e, e, e
    return np.concatenate(out_r), np.concatenate(out_s), np.concatenate(out_e)


_TERRACE_G = 2   # между крышей и стеной бывает 1-2 пикселя сглаженной обводки
_TERRACE_T = 4   # крыша с каждой стороны — не меньше t пикселей подряд: на
                 # нижнем краю стены сглаживание иногда дает 1 пиксель цвета
                 # крыши, и без этого условия стена заливалась гребенкой


def fill_terraces(base, wall, max_len, chunk=1024, wall_id=None,
                  min_w=0, long_len=0, runs=None, ground=None):
    """
    Заливает в base (0/1, на месте) вертикальные полосы стены длиной не
    больше max_len, у которых сразу сверху и сразу снизу — крыша (base).
    Так склеиваются террасы ступенчатого здания: Яндекс рисует стену
    более высокой части поверх крыши более низкой.

    min_w — минимальная ширина залитого участка по горизонтали. В плотной
    застройке под стеной одного дома лежит крыша СОСЕДНЕГО дома того же
    класса; у повернутых домов условие «крыша сверху и снизу»
    выполняется лишь для части столбцов наклонной полосы стены, и
    заливка давала узкий клин между корпусами, склеивая их. Уступ
    одного здания заливается на всю ширину здания, поэтому участки
    уже min_w столбцов (узкие клинья) не заливаются.

    long_len — высокие уступы (длиннее max_len, но не длиннее long_len):
    стена высокого корпуса, стоящего на крыше низкого (промздание
    с башнями). Такая стена — прямоугольный вырез в крыше низкого корпуса,
    окруженный его крышей слева, справа и снизу. Если вырез так окружен
    (см. _fill_enclosed_runs), стена вливается в НИЖНЮЮ крышу, а
    к верхней крыше остается разделительная полоса: у высокого корпуса
    свой сдвиг фундамента (своя стена), склеивать его с низким нельзя.

    runs — заранее найденные полосы wall_runs(wall, max(max_len,
    long_len)); None — найти здесь.

    ground — маска с флагами земли (bleed_mask): если задана, крыша
    сверху может быть отделена от стены узкой полосой (до max_len/4)
    дорожки, подписей и тонкой каймы чужого класса — но не землей
    (см. _terrace_gap_above).
    """
    g, t = _TERRACE_G, _TERRACE_T
    if runs is None:
        runs = wall_runs(wall, max(max_len, long_len), chunk, wall_id)
    rs, cs, ce = runs
    above = np.zeros(len(rs), dtype=bool)
    below = np.zeros(len(rs), dtype=bool)
    for k in range(1, g + 1):
        a_ok = np.ones(len(rs), dtype=bool)
        b_ok = np.ones(len(rs), dtype=bool)
        for j in range(t):
            a_ok &= base[cs - k - j, rs] > 0
            b_ok &= base[ce + k - 1 + j, rs] > 0
        above |= a_ok
        below |= b_ok
    sel = above & below
    top = cs.copy()
    if ground is not None and wall_id is not None:
        cand = np.flatnonzero(below & ~above & ((ce - cs) <= max_len))
        if len(cand):
            # крыша под стеной — не тонкая полоса (у повернутого дома
            # под стеной его нижней стороны бывает узкая светлая лента
            # того же класса — пандус, отмостка), а сама терраса
            gl = max(2 * g + 2, max_len // 4)
            deep = np.ones(len(cand), bool)
            Hb = base.shape[0]
            for j in range(0, gl, 2):
                deep &= base[np.minimum(ce[cand] + g + j, Hb - 1),
                             rs[cand]] > 0
            cand = cand[deep]
            j0 = _terrace_gap_above(base, wall, ground, rs[cand], cs[cand],
                                    gl, t, wall_id)
            # полоса в 1-5 px между крышей и стеной — светлая обводка на
            # стыке двух отдельных объемов (у них свои высоты), а не
            # дорожка: такие уступы, как и раньше, не заливаются
            okc = j0 >= 2 * g + 4
            sel[cand[okc]] = True
            top[cand[okc]] = cs[cand[okc]] - j0[okc] + g
    del above, below, a_ok, b_ok
    if wall_id is not None and min_w > 1:
        sel &= ~_porch_runs(wall, rs, cs, ce, sel & ((ce - cs) <= max_len),
                            wall_id)
    tall = sel & ((ce - cs) > max_len)
    sel &= ~tall
    long_runs = list(zip(rs[tall].tolist(), cs[tall].tolist(),
                         (ce[tall] + g).tolist()))
    runs = []   # (столбец, y0, y1) — заливка откладывается до проверки ширины
    if min_w <= 1:
        for col, y0, y1 in zip(rs[sel], top[sel], ce[sel]):
            base[y0 - g:y1 + g, col] = 1
    else:
        runs = list(zip(rs[sel].tolist(), (top[sel] - g).tolist(),
                        (ce[sel] + g).tolist()))
    # окруженность высоких вырезов проверяется по исходной крыше — до
    # заливки обычных уступов
    tall_fill = (_fill_enclosed_runs(base, long_runs, max(int(min_w), 1),
                                     gap=2 * g + 2,
                                     ids=wall if wall_id is not None else None,
                                     wall_id=wall_id, ground=ground)
                 if long_runs else [])
    if runs:
        _fill_wide_runs(base, runs, int(min_w))
    for y0, y1, x0, x1, part in tall_fill:
        base[y0:y1, x0:x1][part] = 1
    # ниши — по крыше с уже залитыми уступами по бокам
    if long_runs and ground is not None and wall_id is not None:
        for y0, y1, x0, x1, part in _fill_enclosed_runs(
                base, long_runs, max(int(min_w), 1), gap=2 * g + 2,
                ids=wall, wall_id=wall_id, ground=ground, niches=True):
            base[y0:y1, x0:x1][part] = 1


def _terrace_gap_above(base, ids, ground, cols, cs, gmax, t, wall_id,
                       max_other=10):
    """
    Уступ, у которого между стеной и крышей сверху полоса не-крыши:
    дорожка по краю террасы (светлая, класса 0, но не точный цвет земли)
    и тонкая кайма сглаживания, попавшая по цвету в другую категорию
    (4 px). Без этого стена уступа не заливалась, и крышу стилобата
    резала щель во всю длину уступа.

    Для каждой полосы стены (столбец cols, начало cs) смотрит вверх до
    gmax пикселей: крыша base не меньше t пикселей подряд должна
    начаться не дальше gmax, а между ней и стеной — ни одного пикселя
    земли (флаги GROUND_FLAG/LINE_FLAG: между отдельными домами видна
    земля) и не больше max_other пикселей чужих крыш. Возвращает
    расстояние до крыши (0 — не подходит). Векторно по всем полосам.
    """
    n = len(cols)
    L = gmax + t
    j = np.arange(1, L + 1)
    yy = cs[:, None] - j[None, :]                 # пиксели над стеной
    valid = yy >= 0
    yy = np.maximum(yy, 0)
    cc = np.broadcast_to(cols[:, None], yy.shape)
    roof = (base[yy, cc] > 0) & valid
    v = ids[yy, cc]
    gr = ground[yy, cc]
    # первая позиция, с которой t пикселей подряд — крыша
    c = np.zeros((n, L + 1), np.int16)
    np.cumsum(roof, axis=1, out=c[:, 1:])
    win = (c[:, t:] - c[:, :-t]) == t             # (n, L - t + 1)
    has = win[:, :gmax].any(axis=1)
    j0 = np.where(has, np.argmax(win[:, :gmax], axis=1), 0)
    # пиксели между стеной и крышей
    gapm = j[None, :] - 1 < j0[:, None]
    bad_g = ((gr == GROUND_FLAG) | (gr == LINE_FLAG)) & gapm
    other = (v > 0) & (v < wall_id) & ~roof & gapm
    ok = has & (j0 > 0) & ~bad_g.any(axis=1) & \
        (other.sum(axis=1) <= max_other) & \
        valid[np.arange(n), np.maximum(j0 + t - 1, 0)]
    return np.where(ok, j0, 0)


def _porch_runs(ids, rs, cs, ce, sel, wall_id, max_share=0.25, flank=24):
    """
    Крыльцо или пристройка перед зданием под стеной с подписью: подпись
    (название магазина) лежит на верхней кромке стены над низкой крышей
    крыльца, и полоса стены, начавшаяся подписью, заливалась как уступ —
    крыльцо вливалось в здание, у крыши появлялся «язык» через стену, а
    фундамент крыльца опускался на высоту здания. У настоящей террасы
    нижняя крыша идет вдоль большей части стены, а крыльцо узкое.

    Среди выбранных полос (sel), начинающихся подписью, ищет группы
    (соседние столбцы) уже max_share ширины полосы стены над ними (стена
    и подписи по строке, разрывы до 3 px). Возвращает маску полос,
    которые не заливать.

    Группа, зажатая с обеих сторон уступом (выбранными полосами без
    подписи на ширину flank px), — подпись посреди длинного уступа
    (название школы на корпусе), а не крыльцо: под стеной рядом с
    крыльцом земля, и соседние столбцы не выбраны. Такую группу
    заливают, иначе в крыше остается дыра под подписью.
    """
    out = np.zeros(len(rs), bool)
    H, W = ids.shape
    lab_top = np.zeros(len(rs), bool)
    idx = np.flatnonzero(sel)
    if not len(idx):
        return out
    for k in range(3):
        lab_top[idx] |= \
            ids[np.minimum(cs[idx] + k, H - 1), rs[idx]] == LABEL_ID
    idx = np.flatnonzero(lab_top)
    if not len(idx):
        return out
    runs = [(int(rs[i]), int(cs[i]), int(ce[i])) for i in idx]
    order = {r: i for r, i in zip(runs, idx)}
    # полосы уступа без подписи, по столбцам — для проверки соседей
    plain = np.flatnonzero(sel & ~lab_top)
    plain = plain[np.argsort(rs[plain], kind="stable")]
    p_col = rs[plain]

    def flanked(lo, hi, y0, y1):
        """Столбцы [lo, hi) почти все заняты полосами уступа, которые
        перекрывают по высоте отрезок [y0, y1)."""
        i0, i1 = np.searchsorted(p_col, [lo, hi])
        j = plain[i0:i1]
        j = j[(cs[j] < y1) & (ce[j] > y0)]
        return len(np.unique(rs[j])) >= 0.75 * (hi - lo)

    for grp in _group_runs(runs):
        c0 = runs[grp[0]][0]
        c1 = runs[grp[-1]][0] + 1
        gy0 = min(runs[i][1] for i in grp)
        gy1 = max(runs[i][2] for i in grp)
        if flanked(c0 - flank, c0, gy0, gy1) and \
                flanked(c1, c1 + flank, gy0, gy1):
            continue
        y = int(np.median([runs[i][1] for i in grp])) + \
            max(2, int(np.median([runs[i][2] - runs[i][1] for i in grp])) // 2)
        if y >= H:
            continue
        row = np.asarray(ids[y])
        wl = (row == wall_id) | (row == LABEL_ID)
        # ширина полосы стены по строке: от группы влево и вправо,
        # разрывы до 3 px
        def reach(x, step):
            gap, last = 0, x
            while 0 <= x < W and gap <= 3:
                if wl[x]:
                    gap, last = 0, x
                else:
                    gap += 1
                x += step
            return last
        a = reach(c0, -1)
        b = reach(c1 - 1, 1)
        if (c1 - c0) < max_share * (b - a + 1):
            for i in grp:
                out[order[runs[i]]] = True
    return out


def _group_runs(runs):
    """
    Группы вертикальных отрезков (столбец, y0, y1): отрезки соседних
    столбцов, перекрывающиеся по высоте, — одна группа. runs сортируется
    на месте; возвращается список групп (списки номеров отрезков).
    """
    runs.sort()
    n = len(runs)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    by_col = {}
    for i, (c, _, _) in enumerate(runs):
        by_col.setdefault(c, []).append(i)
    # Шов между секциями сглажен и местами прерывается (отдельные
    # столбцы не проходят условие), поэтому связываются отрезки через
    # пропуск до 4 столбцов
    for c, idx in by_col.items():
        for dc in range(1, 5):
            nxt = by_col.get(c + dc)
            if not nxt:
                continue
            for i in idx:
                for j in nxt:
                    if runs[i][1] < runs[j][2] and runs[j][1] < runs[i][2]:
                        a, b = find(i), find(j)
                        if a != b:
                            parent[b] = a
    del by_col
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _fill_enclosed_runs(base, runs, min_w, gap, ids=None, wall_id=None,
                        ground=None, niches=False):
    """
    Высокие уступы: из отрезков стены runs (столбец, y0, y1) отбирает
    группы, которые образуют вырез в крыше base, и возвращает отрезки для
    заливки (с отступом gap от верхней крыши).

    Группа принимается, если она не уже 3·min_w и крыша есть и слева, и
    справа от нее не меньше чем в 60% строк ее высоты. Так отличается
    стена корпуса, стоящего на крыше низкого корпуса (вырез, окруженный
    крышей с трех сторон), от стены дома над крышей соседа через узкий
    двор: там сбоку от стены земля, а не крыша.

    Сбоку от выреза бывает боковая стена высокого корпуса (псевдо-3D) и
    подписи, поэтому «крыша сбоку» ищется так: от края группы наружу
    пропускаются пиксели стены и подписей (по маске номеров ids, не
    дальше 3·min_w), и первый другой пиксель должен быть крышей.

    niches=True — только узкие группы (от min_w до 3·min_w): ниша, где
    стена верхнего блока у входа опущена ниже общей полосы стены. По
    бокам ниши — обычные уступы, поэтому вызывается после их заливки.
    Ниша принимается, только если крыша по бокам почти во всех строках
    (90%) и внутри выреза нет земли (ground: флаги земли, ids: пиксели
    вне всех классов) — у двора или проезда между корпусами внизу всегда
    видна земля.
    """
    H, W = base.shape
    out = []
    reach = 3 * min_w
    # Стена одного корпуса местами прерывается (подпись, перелом стены),
    # и отрезки распадаются на соседние группы; группы, между которыми
    # меньше reach столбцов и которые перекрываются по высоте, —
    # один вырез
    boxes = []
    for idx in _group_runs(runs):
        boxes.append([runs[idx[0]][0], runs[idx[-1]][0] + 1,
                      min(runs[i][1] for i in idx),
                      max(runs[i][2] for i in idx), list(idx)])
    boxes.sort()
    merged = []
    for bx in boxes:
        last = merged[-1] if merged else None
        if (last is not None and bx[0] - last[1] < reach
                and bx[2] < last[3] and last[2] < bx[3]):
            last[1] = max(last[1], bx[1])
            last[2], last[3] = min(last[2], bx[2]), max(last[3], bx[3])
            last[4].extend(bx[4])
        else:
            merged.append(bx)
    for c0, c1, ya, yb, idx in merged:
        narrow = c1 - c0 < 3 * min_w
        if yb <= ya or narrow != niches or \
                (narrow and (c1 - c0 < min_w or ground is None
                             or ids is None)):
            continue
        if narrow:
            gb = ground[ya:yb, c0:c1]
            if ((gb == GROUND_FLAG) | (gb == LINE_FLAG)).any() or \
                    (ids[ya:yb, c0:c1] == 0).sum() > 0.005 * gb.size:
                continue
        rows = np.arange(ya, yb, 2)
        good = 0
        for y in rows:
            ok = True
            for a, b, rev in ((max(c0 - reach, 0), c0, True),
                              (c1, min(c1 + reach, W), False)):
                if b <= a:
                    ok = False
                    break
                roof = base[y, a:b] > 0
                if ids is not None:
                    v = ids[y, a:b]
                    skip = ((v == wall_id) | (v == LABEL_ID)) & ~roof
                else:
                    skip = np.zeros(b - a, bool)
                if rev:
                    roof, skip = roof[::-1], skip[::-1]
                # 1-3 пикселя сглаженного шва (стык боковой стены
                # и крыши) перед крышей не мешают: проход между отдельными
                # домами шире
                other = np.flatnonzero(~skip)
                if not len(other) or not roof[other[:3]].any():
                    ok = False
                    break
            good += ok
        if good < (0.9 if narrow else 0.6) * len(rows):
            continue
        # Заливается не только сами отрезки, но и связная с ними стена и
        # подписи в рамке выреза: боковая стена высокого корпуса и
        # столбцы, где отрезок прервался, иначе оставались узкие щели.
        # Верх рамки — на gap ниже верхней крыши (разделительная полоса),
        # куски, дошедшие до боковых краев рамки, не берутся — они
        # уходят за пределы крыши низкого корпуса
        x0, x1 = max(c0 - reach, 0), min(c1 + reach, W)
        y0, y1 = ya + gap, yb
        if y1 <= y0:
            continue
        roof = base[y0:y1, x0:x1] > 0
        if ids is not None:
            v = ids[y0:y1, x0:x1]
            cand = ((v == wall_id) | (v == LABEL_ID)) & ~roof
        else:
            cand = np.zeros(roof.shape, bool)
        seed = np.zeros(roof.shape, bool)
        for i in idx:
            c, a, b = runs[i]
            a = max(a + gap, y0)
            if b > a:
                seed[a - y0:b - y0, c - x0] = True
        cand |= seed
        n, lbl = cv2.connectedComponents(cand.astype(np.uint8), connectivity=4)
        keep = np.zeros(n, bool)
        keep[np.unique(lbl[seed])] = True
        if x0 > 0:
            keep[np.unique(lbl[:, 0])] = False
        if x1 < W:
            keep[np.unique(lbl[:, -1])] = False
        keep[0] = False
        part = keep[lbl] & cand
        if part.any():
            out.append((y0, y1, x0, x1, part))
    return out


def _fill_wide_runs(base, runs, min_w):
    """
    Заливает вертикальные отрезки runs (столбец, y0, y1) в base, оставляя
    только участки шире min_w по горизонтали. Отрезки соседних столбцов,
    перекрывающиеся по высоте, собираются в группы; группа заливается,
    если занимает не меньше min_w столбцов (или это тонкий вертикальный
    шов в несколько столбцов).
    """
    for idx in _group_runs(runs):
        c0 = runs[idx[0]][0]
        c1 = runs[idx[-1]][0] + 1
        # Ширина группы меряется числом столбцов, а не открытием по
        # строкам: шов между секциями одного дома — тонкая наклонная
        # полоса через всю ширину здания, и в каждой строке ее кусок
        # короткий, а клин между соседними домами узок по столбцам
        # Совсем тонкие группы (1–4 столбца) — вертикальные линии-швы
        # стены между секциями крыши, их заливка нужна как раньше
        if max(3, min_w // 8) < c1 - c0 < min_w:
            continue
        for i in idx:
            c, a, b = runs[i]
            base[a:b, c] = 1


def tile_pixel_color(png_bytes, px, py, radius=1):
    """Медианный цвет RGB окрестности пикселя тайла (для пипетки)."""
    if not png_bytes:
        return None
    buf = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    x0, x1 = max(0, px - radius), min(w, px + radius + 1)
    y0, y1 = max(0, py - radius), min(h, py + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    patch = rgb[y0:y1, x0:x1].reshape(-1, 3)
    med = np.median(patch, axis=0)
    return tuple(int(v) for v in med)


# ----------------------------------------------------------------------
# Построение маски по тайлам
# ----------------------------------------------------------------------

def _wall_below(col, a, n_cls, max_gap=3):
    """
    Высота стены под крышей категории a в столбце col (сверху вниз от
    края крыши): самая длинная полоса стены, над которой (через не
    больше 2 px обводки) лежит крыша a. Крыша по пути прерывается
    1-пиксельными линиями, подписями, узкими полосками других цветов
    и дорог под полупрозрачной крышей, поэтому столбец просматривается
    до земли шире max_gap или чужой крыши шире 20 px.
    """
    if not len(col):
        return 0
    d = np.flatnonzero(np.diff(col.astype(np.int16))) + 1
    starts = np.concatenate(([0], d))
    ends = np.concatenate((d, [len(col)]))
    best = 0
    prev = -1           # значение последней значимой (> 2 px) полосы
    for s0, e0 in zip(starts.tolist(), ends.tolist()):
        v, n = int(col[s0]), e0 - s0
        if v == WALL_ID:
            if prev == a:
                best = max(best, n)
        elif v == 0 and n > max_gap:
            break
        elif 1 <= v <= n_cls and v != a and n > 20:
            break
        # короткие просветы земли и подписи (белая линия дорожки вдоль
        # края крыши) не отделяют стену от крыши над ними
        if n > 2 and not (v in (0, LABEL_ID) and n <= max_gap):
            prev = v
    return best


class MaskBuilder:
    """
    Собирает маску классов зданий, принимая тайлы по одному.

    ranges — список классов, каждый класс — список пар (lower, upper) RGB
    (у класса может быть несколько цветовых диапазонов). В маске каждому
    пикселю присваивается номер класса (1..N) или 0 (фон). Память — один
    байт на пиксель независимо от числа классов. При пересечении
    диапазонов приоритет у класса, который идет раньше в списке.
    """

    def __init__(self, tx_min, tx_max, ty_min, ty_max, ranges=None,
                 lut=True):
        # lut=False — разбор тайла без таблицы цветов (результат тот же):
        # для нескольких десятков тайлов (полоса под краем области, см.
        # measure_edge_walls) таблица на 16 МБ не окупается
        self._use_lut = lut
        if ranges is None:
            ranges = [[(DEFAULT_LOWER, DEFAULT_UPPER)]]
        self.tx_min = tx_min
        self.ty_min = ty_min
        self.width = (tx_max - tx_min + 1) * TILE_SIZE
        self.height = (ty_max - ty_min + 1) * TILE_SIZE
        self.ranges = [[(np.array(lo, dtype=np.uint8),
                         np.array(hi, dtype=np.uint8)) for lo, hi in rl]
                       for rl in ranges]
        # «просвечивающие» варианты диапазонов каждого класса
        ref = np.array(REF_BACKGROUND, dtype=np.float64)
        shifts = [np.round(ROOF_BLEED * (np.array(g, np.float64) - ref))
                  for g in BLEED_GROUNDS]
        # земля, почти не меняющая цвет крыши (асфальт, двор, фон), не дает
        # нового оттенка — только дублирует основной диапазон и дотягивается
        # до цвета стен. Оставляем заметные сдвиги (газон, дорожки)
        shifts = [sh for sh in shifts if np.abs(sh).max() >= 2]
        self.bleed = []
        for rl in self.ranges:
            bl = []
            for lo, hi in rl:
                for sh in shifts:
                    blo = np.clip(lo.astype(np.float64) + sh, 0, 255)
                    bhi = np.clip(hi.astype(np.float64) + sh, 0, 255)
                    bl.append((blo.astype(np.uint8), bhi.astype(np.uint8)))
            self.bleed.append(bl)
        self.mask = np.zeros((self.height, self.width), dtype=np.uint8)
        # отдельная маска «просвечивающих» пикселей (номер класса или 0):
        # основная разметка — категории, стены, подписи — от нее не
        # меняется, иначе часть стен теряла метку стены
        self.bleed_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        self._runs = None    # полосы стен для fill_terraces (кэш)
        self._lut = None     # таблица цвет -> код (см. _color_lut)

    def _color_lut(self):
        """
        Таблица на все 2^24 цветов (16 МБ): код пикселя одним байтом.
        Биты 0-2 — первый (по приоритету) класс, в диапазон которого
        попал цвет; биты 3-5 — первый класс по «просвечивающим»
        диапазонам; биты 6-7 — земля: 2 — точный цвет земли
        (REF_BACKGROUND, BLEED_GROUNDS), 1 — в допуске ±2.

        Раньше на каждый тайл шло ~50 вызовов inRange с булевыми
        обновлениями — треть времени разбора тайла. Диапазоны —
        параллелепипеды в кубе цветов, поэтому таблица заполняется
        срезами за доли секунды, а результат тот же: приоритет классов
        соблюдается проверкой «код еще пуст». None — классов больше 7,
        в 3 бита номер не помещается (тогда разбор по-старому).
        """
        if len(self.ranges) > 7:
            return None
        # Буфер берется больше 32 МБ, а используется 16 МБ (лишние
        # страницы не трогаются и памяти не занимают). Освобождение блока
        # 16 МБ поднимало у glibc порог mmap до 16 МБ, и дальше крупные
        # временные массивы обработки шли в кучу, а не в mmap: куча
        # дробилась, и пик памяти рос на 15-30 МБ. Блоки больше 32 МБ
        # порог не меняют
        lut = np.zeros(33 * 2 ** 20, np.uint8)[:2 ** 24].reshape(
            256, 256, 256)

        def box(lo, hi):
            return tuple(slice(int(a), int(b) + 1) for a, b in zip(lo, hi))

        for idx, range_list in enumerate(self.ranges, start=1):
            for lo, hi in range_list:
                sub = lut[box(lo, hi)]
                sub[(sub & 7) == 0] |= idx
        for idx, range_list in enumerate(self.bleed, start=1):
            for lo, hi in range_list:
                sub = lut[box(lo, hi)]
                sub[(sub & 0x38) == 0] |= idx << 3
        grounds = (REF_BACKGROUND,) + tuple(BLEED_GROUNDS)
        for gc in grounds:
            g = np.array(gc, np.int16)
            sub = lut[box(np.clip(g - 2, 0, 255), np.clip(g + 2, 0, 255))]
            sub[(sub & 0xC0) == 0] |= 0x40
        for gc in grounds:
            lut[gc] = (lut[gc] & 0x3F) | 0x80
        return lut.reshape(-1)

    def add_tile(self, tx, ty, png_bytes):
        """Декодирует тайл и вписывает его маску. RGB сразу освобождается."""
        if not png_bytes:
            return False
        buf = np.frombuffer(png_bytes, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)  # BGR
        if img is None:
            return False
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self._runs = None    # маска меняется — кэш полос стен устарел
        px = (tx - self.tx_min) * TILE_SIZE
        py = (ty - self.ty_min) * TILE_SIZE
        h = min(rgb.shape[0], TILE_SIZE)
        w = min(rgb.shape[1], TILE_SIZE)
        region = self.mask[py:py + h, px:px + w]
        bregion = self.bleed_mask[py:py + h, px:px + w]
        n_cls = len(self.ranges)
        if self._lut is None and self._use_lut:
            self._lut = self._color_lut()
        if self._lut is not None:
            t = rgb[:h, :w]
            code = self._lut[(t[..., 0].astype(np.int32) << 16)
                             | (t[..., 1].astype(np.int32) << 8)
                             | t[..., 2]]
            cls = code & 7
            empty = region == 0
            region[empty] = cls[empty]
            free = (region == 0) | (region > n_cls)
            bl = (code >> 3) & 7
            sel = (bl > 0) & free & (bregion == 0)
            bregion[sel] = bl[sel]
            gcode = code >> 6
            bregion[(gcode == 2) & ((bregion == 0)
                                    | (bregion == LINE_FLAG))] = GROUND_FLAG
            bregion[(gcode == 1) & (bregion == 0)] = LINE_FLAG
            is_ground = gcode == 2
        else:
            for idx, range_list in enumerate(self.ranges, start=1):
                for lo, hi in range_list:
                    m = cv2.inRange(rgb, lo, hi)[:h, :w]
                    region[(m > 0) & (region == 0)] = idx
            # просвечивающие варианты — в отдельную маску и только там, где
            # нет основного цвета какой-либо категории
            free = (region == 0) | (region > n_cls)   # фон, стена или подпись
            for idx, range_list in enumerate(self.bleed, start=1):
                for lo, hi in range_list:
                    m = cv2.inRange(rgb, lo, hi)[:h, :w]
                    bregion[(m > 0) & free & (bregion == 0)] = idx
            # чистая земля — для сшивки дорожек (bridge_gaps): между
            # отдельными домами видна земля, а дорожки на крыше стилобата
            # другого цвета
            for gc in (REF_BACKGROUND,) + tuple(BLEED_GROUNDS):
                g = np.array(gc, np.int16)
                m = cv2.inRange(rgb, np.clip(g, 0, 255).astype(np.uint8),
                                np.clip(g, 0, 255).astype(np.uint8))[:h, :w]
                bregion[(m > 0) & ((bregion == 0)
                                   | (bregion == LINE_FLAG))] = GROUND_FLAG
                lo = np.clip(g - 2, 0, 255).astype(np.uint8)
                hi = np.clip(g + 2, 0, 255).astype(np.uint8)
                m = cv2.inRange(rgb, lo, hi)[:h, :w]
                bregion[(m > 0) & (bregion == 0)] = LINE_FLAG
            is_ground = None

        # Пиксели подписей: белый ореол текста, насыщенные иконки,
        # темный текст. По ним разрешено затягивать вырезы в зданиях.
        r = rgb[:h, :w].astype(np.int16)
        # максимум и минимум по каналам в uint8 средствами OpenCV —
        # в разы быстрее r.max(axis=2); разность mx - mn не отрицательна
        c0, c1, c2 = cv2.split(rgb[:h, :w])
        mx = cv2.max(cv2.max(c0, c1), c2)
        mn = cv2.min(cv2.min(c0, c1), c2)
        # Порог темного 130, а не выше: обводки зданий (~150-200) не должны
        # считаться подписями, иначе соседние здания склеиваются через них.
        label = (mn >= 249) | (mx - mn >= 40) | (mx <= 130)
        # «Холодные» пиксели: зеленый или синий канал заметно выше
        # красного. Все здания и фоны Яндекса теплые или нейтральные,
        # холодными бывают только смеси полупрозрачного бирюзового/синего
        # текста с крышей (и газоны, которые и так насыщенные).
        rr, gg, bb = r[..., 0], r[..., 1], r[..., 2]
        cold = (gg >= rr + 4) | (bb >= rr + 4)
        # Сиреневые крыши учебных зданий сами «холодные»: вся крыша вместе
        # с текстом на ней сливалась в одно большое пятно, отбрасывалась
        # как «не подпись», и текст оставлял в крыше дыры. Поэтому
        # холодными считаются только пиксели вне диапазонов категорий и
        # не стены (стены цветных зданий тоже холодные, но остаются
        # стенами — см. ниже)
        cold &= (region == 0) & ~((mn >= 190) & (mx <= 235)
                                  & (mx - mn <= 35))
        # убираем крупные сплошные пятна: светлый газон «холодный»,
        # насыщенный газон «яркий», дорога белая — но это не подписи.
        # Иначе лечение вырезов заливало треугольники газона у ступенек
        # зданий, и ступенька превращалась в диагональ
        cand = (label | cold).astype(np.uint8)
        n_c, comp_c, st_c, _ = cv2.connectedComponentsWithStats(cand, 8)
        big = np.zeros(n_c, dtype=bool)
        big[1:] = st_c[1:, cv2.CC_STAT_AREA] > LABEL_MAX_AREA
        small = ~big[comp_c]
        label = label & small
        cold = cold & small
        # Теплый полупрозрачный ореол текста поверх здания. Условие
        # r-b >= 3 отсекает нейтральные светлые фоны (асфальт дворов,
        # подложки территорий), точные цвета фона исключены явно.
        halo = ((mn >= 232) & (mx <= 254) & (rr - bb >= 3)
                & ~((rr == 252) & (gg == 252) & (bb == 247))
                & ~((rr == 246) & (gg == 246) & (bb == 242)))
        # Нейтральный ореол: на серых крышах полупрозрачный белый ореол
        # смешивается в нейтральный светлый серый, неотличимый по цвету
        # от асфальта дворов. Различаем по контексту: нейтральный светлый
        # пиксель считается ореолом, только если рядом (~6 px) есть
        # «ядро» подписи — темный текст, белый центр, иконка, холодный.
        core = label | cold
        neutral = ((mn >= 230) & (mx <= 250) & (mx - mn <= 10)
                   & ~((rr == 246) & (gg == 246) & (bb == 242)))
        near_core = cv2.dilate(core.astype(np.uint8),
                               cv2.getStructuringElement(
                                   cv2.MORPH_ELLIPSE, (13, 13))) > 0
        # Стены зданий: приглушенные умеренно насыщенные оттенки.
        # Проверяются РАНЬШЕ подписей: стены цветных зданий (сиреневые,
        # розовые) тоже «холодные»/«насыщенные», но должны остаться
        # стенами (heal-only), иначе корпуса склеятся через них.
        wall = (mn >= 190) & (mx <= 235) & (mx - mn <= 35)
        # Стена высокого корпуса поверх светлой крыши промздания
        # (241,240,238) — (236,235,232): на единицу светлее порога стен.
        # Порог целиком не поднимаем: (236,236,231) — заливка парковок,
        # (236,236,235) — серые подложки. Стена отличается оттенком:
        # красный выше зеленого на 1, синий ниже зеленого на 2-4
        wall |= ((mx == 236) & (rr - gg == 1) & (gg - bb >= 2)
                 & (gg - bb <= 4))
        region[wall & (region == 0)] = WALL_ID
        # Ореолы (теплые и нейтральные) засчитываются только рядом с
        # «ядром» подписи: ореол без текста не бывает. Иначе на участках
        # с другим оттенком фона (например, 250,245,235) подписью
        # считался бы весь фон, и заращивание прирастало бы к фону.
        # Точные цвета земли (фон, подложки территорий) ореолом не
        # считаются: рядом с «ядром» — светлым холодным верхом забора или
        # значком на земле — подложка двора становилась «подписью», и
        # высота стены дома мерилась сквозь нее до стены забора ниже
        if is_ground is None:
            is_ground = np.zeros(mx.shape, bool)
            for gc in (REF_BACKGROUND,) + tuple(BLEED_GROUNDS):
                is_ground |= (rr == gc[0]) & (gg == gc[1]) & (bb == gc[2])
        region[(label | cold | ((halo | neutral) & near_core & ~is_ground))
               & (region == 0)] = LABEL_ID
        return True

    def class_mask(self, idx, terrace_px=0, terrace_min_w=0):
        """Бинарная маска (0/255) класса с номером idx (1..N).

        terrace_px — максимальная высота уступа ступенчатого здания в
        пикселях: полоса стены, зажатая по вертикали между крышами этого
        же класса сверху и снизу, заливается (это внутренний уступ одного
        здания, а не граница между зданиями). terrace_min_w — заливаются
        только участки уступа не уже этого (клинья между соседними
        домами — нет).


        Просвечивающие участки (крыша над газоном, дорожкой и т.п.)
        добавляются, только если примыкают к основной крыше этого же
        класса — похожий цвет в стороне от зданий не засчитывается."""
        self._lut = None   # тайлы разобраны — таблица цветов не нужна
        base = _eq_u8(self.mask, idx)
        # тонкие полосы (тропинки, дороги снаружи крыши) отбрасываются
        # открытием: иначе они прилипают к зданию отростками. Тонкая полоса
        # под самой крышей станет узким каналом, его закроет правило щелей.
        # Открытие считается полосами по 1024 строки с запасом — без
        # временной маски на всю область
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        H = self.bleed_mask.shape[0]
        bleed = np.zeros(self.bleed_mask.shape, np.uint8)
        mg = 12
        for r0 in range(0, H, 1024):
            r1 = min(r0 + 1024, H)
            a0, a1 = max(r0 - mg, 0), min(r1 + mg, H)
            strip = _eq_u8(self.bleed_mask[a0:a1], idx)
            if strip.any():
                cv2.morphologyEx(strip, cv2.MORPH_OPEN, k, dst=strip)
                bleed[r0:r1] = strip[r0 - a0:r0 - a0 + (r1 - r0)]
        if bleed.any() and base.any():
            # Просвечивающий участок засчитывается, только если примыкает
            # к настоящей крыше — куску основного цвета не меньше 2000
            # пикселей и не меньше половины самого участка. Иначе к паре
            # пикселей похожего цвета (сглаженный край дороги)
            # «приклеивались» целые парковки.
            # Участки находятся как внешние контуры, а каждый проверяется
            # в своей рамке: карта номеров на всю область не строится
            # (она занимала 2 байта на пиксель всей области).
            cnts, _ = cv2.findContours(bleed, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            H, W = base.shape
            k3 = np.ones((3, 3), np.uint8)
            add = []
            def comp_of(c, x0, y0, x1, y1):
                comp = np.zeros((y1 - y0, x1 - x0), np.uint8)
                cv2.drawContours(comp, [c - np.array([[x0, y0]])], -1, 1, -1)
                comp &= bleed[y0:y1, x0:x1]   # дыры участка не заливаем
                return comp

            for c in cnts:
                x, y, w, h = cv2.boundingRect(c)
                # окно с запасом: крыша рядом. Запас не больше 512 px —
                # иначе у крупных участков окно разрасталось до всей области
                pad = min(max(w, h), 512)
                x0, y0 = max(x - pad, 0), max(y - pad, 0)
                x1, y1 = min(x + w + pad, W), min(y + h + pad, H)
                roof = base[y0:y1, x0:x1]
                # Быстрый отсев без рисования: крыши в окне меньше, чем
                # нужно по правилу (2000 px и половина участка), — участок
                # не подключается. Так отпадают огромные «участки» вроде
                # розовой территории больницы, похожей по цвету на крышу
                a_est = cv2.contourArea(c)
                n_roof = int(np.count_nonzero(roof))
                if n_roof < 2000 or n_roof < 0.45 * a_est:
                    continue
                comp = comp_of(c, x0, y0, x1, y1)
                area = int(comp.sum())
                if area == 0:
                    continue
                touch = cv2.dilate(comp, k3)
                cv2.bitwise_and(touch, roof, dst=touch)
                if not touch.any():
                    continue
                del comp
                n_r, lbl_r, st_r, _ = cv2.connectedComponentsWithStats(
                    roof, 8, cv2.CV_16U)
                if n_r >= 65535:
                    n_r, lbl_r, st_r, _ = cv2.connectedComponentsWithStats(
                        roof, 8, cv2.CV_32S)
                ids = np.unique(lbl_r[touch > 0])
                del lbl_r, touch
                ids = ids[ids > 0]
                if not len(ids):
                    continue
                roof_area = int(st_r[ids, cv2.CC_STAT_AREA].max())
                if roof_area >= 2000 and roof_area >= 0.5 * area:
                    add.append((c, x0, y0, x1, y1))
            del cnts
            # участки рисуются заново в конце: держать их маски в списке —
            # лишняя память на больших областях
            for c, x0, y0, x1, y1 in add:
                base[y0:y1, x0:x1][comp_of(c, x0, y0, x1, y1) > 0] = 1
        del bleed
        if terrace_px > 0 and base.any():
            # высокие уступы (корпус на крыше корпуса) — до 5 обычных:
            # их отличает не высота, а то, что крыша окружает стену с трех
            # сторон (см. fill_terraces)
            lim = 5 * int(terrace_px)
            # полосы стен одни на все категории — считаются один раз
            if self._runs is None or self._runs[0] != lim:
                self._runs = (lim, wall_runs(self.mask, lim,
                                             wall_id=WALL_ID))
            fill_terraces(base, self.mask, int(terrace_px), wall_id=WALL_ID,
                          min_w=terrace_min_w, long_len=lim,
                          runs=self._runs[1], ground=self.bleed_mask)
        base *= np.uint8(255)            # 0/1 -> 0/255 на месте, без копии
        return base

    def absorb_faded_roofs(self, terrace_px, min_w):
        """
        Части крыш высоких зданий, ушедшие в чужую категорию, —
        возвращаются своей крыше (маска номеров меняется на месте).

        Яндекс рисует крышу высокого здания полупрозрачной: над дорогой,
        газоном или тротуаром ее оттенок смешивается с подложкой и
        попадает в основной диапазон ДРУГОЙ категории (нежилая крыша над
        белой дорогой — «культурные», жилая над газоном — «общественные»).
        Такой кусок выходил отдельным мелким «зданием» без стены, а
        настоящая крыша обрывалась на границе подложки.

        Кусок категории B переносится в категорию A, если:
        - он невелик (не выше 2·terrace_px, не шире 8·terrace_px);
        - сразу под ним (не дальше 3 px, сквозь тонкую полосу стены —
          обводку территории под полупрозрачной крышей — не дальше
          3 + 0.08·terrace_px) — крыша A не меньше чем в 70%
          его столбцов: кусок продолжает крышу A вверх, за ее дальний от
          стены край, и не выходит за нее вбок. У настоящего отдельного
          здания под крышей видна своя стена, а не чужая крыша;
        - у крыши A под этими столбцами видна высокая стена (верхний
          квартиль не меньше 1.5·terrace_px): полупрозрачны только
          высокие здания, у низких такое правило склеивало бы с домом
          площадки и дворы похожего цвета у его дальнего края;
        - под куском нет своей стены (в столбцах, выступающих за крышу A):
          иначе это отдельное низкое здание, закрытое крышей соседа.
        """
        self._lut = None   # тайлы разобраны — таблица цветов не нужна
        n_cls = len(self.ranges)
        tp = float(terrace_px)
        if tp <= 0 or n_cls < 2:
            return 0
        H, W = self.mask.shape
        tall = 1.5 * tp
        max_h, max_w = 2 * tp, 8 * tp
        g = 3
        g_far = g + max(int(0.08 * tp), 0)
        # своя стена (см. ниже): не короче ~0.7 м, не меньше чем в 6
        # столбцах (~0.25 м) — у сараев за высоткой видна лишь узкая
        # косая боковая стена в 10-11 столбцов
        wall_min = max(15, int(0.12 * tp))
        own_cols = 6
        moved = 0
        for b in range(1, n_cls + 1):
            mb = _eq_u8(self.mask, b)
            if not mb.any():
                continue
            cnts, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            del mb
            todo = []
            for c in cnts:
                x, y, w, h = cv2.boundingRect(c)
                if (w < min_w or h < 3 or h > max_h or w > max_w
                        or y + h + g_far >= H):
                    continue
                todo.append((c, x, y, w, h))
            del cnts
            for c, x, y, w, h in todo:
                sub = self.mask[y:y + h, x:x + w]
                comp = np.zeros((h, w), np.uint8)
                cv2.drawContours(comp, [c - np.array([[x, y]])], -1, 1, -1)
                comp &= (sub == b).view(np.uint8)
                cols = np.flatnonzero(comp.any(axis=0))
                if len(cols) < min_w:
                    continue
                # нижний пиксель куска в каждом столбце
                yb = h - 1 - np.argmax(comp[::-1, cols], axis=0) + y
                xs = cols + x
                below = np.zeros((g_far, len(cols)), np.uint8)
                for k in range(g_far):
                    yk = np.minimum(yb + 1 + k, H - 1)
                    bk = self.mask[yk, xs]
                    # крыша над газоном (просвечивающий вариант цвета)
                    # лежит в bleed_mask — это тоже крыша
                    bl = self.bleed_mask[yk, xs]
                    below[k] = np.where((bk == 0) & (bl > 0)
                                        & (bl < GROUND_FLAG), bl, bk)
                is_roof = (below >= 1) & (below <= n_cls) & (below != b)
                # дальше g пикселей крыша A ищется только сквозь стену и
                # подписи: сквозь полупрозрачную крышу видна темная
                # обводка территории (забор) под ней, и между краем крыши
                # и куском ложилась полоса «стены» в 8-10 px
                # (на стыке полосы и крыши — 1 пиксель сглаживания)
                thru = (below == WALL_ID) | (below == LABEL_ID)
                thru[:g] = True
                n_bad = np.cumsum(~thru, axis=0)
                is_roof[1:] &= n_bad[:-1] <= 1
                first = np.where(is_roof.any(axis=0),
                                 below[np.argmax(is_roof, axis=0),
                                       np.arange(len(cols))], 0)
                vals, cnt = np.unique(first[first > 0], return_counts=True)
                if not len(vals):
                    continue
                a = int(vals[np.argmax(cnt)])
                hit = first == a
                # столбцы, где до g_far сплошная стена (кусок примыкает
                # к стене соседнего дома сбоку), не решают ни за, ни против
                open_cols = (n_bad[-1] > 0) | hit
                if (hit.sum() < 0.7 * open_cols.sum()
                        or open_cols.sum() < 0.5 * len(cols)):
                    continue
                # Своя стена под куском — это отдельное низкое здание,
                # частично закрытое поднятой крышей высокого соседа
                # (павильон у торца дома, сарай за высоткой), а не
                # полупрозрачный край крыши: у края крыши над газоном
                # или дорогой стены нет, под ним сразу земля или крыша A.
                # Стена видна в столбцах куска, выступающих за крышу A
                # вбок (там ее не закрывает сосед), — сплошная полоса
                # стены сразу под куском. Нужна полоса в несколько
                # столбцов: одиночный столбец бывает обводкой дороги.
                if self._own_wall_cols(xs[~hit], yb[~hit] + 1, g,
                                       wall_min) >= own_cols:
                    continue
                # высота стены под крышей A в этих столбцах (каждый
                # 4-й столбец — для оценки хватает); столбец ищется вниз
                # не дальше 40·terrace_px (крыша + стена высотки)
                walls = []
                lim = int(40 * tp)
                for xi, y0 in zip(xs[hit][::4], (yb[hit] + 1)[::4]):
                    walls.append(_wall_below(
                        self.mask[y0:min(y0 + lim, H), xi], a, n_cls,
                        max_gap=max(3, int(tp / 4))))
                if not walls or np.percentile(walls, 75) < tall:
                    continue
                sub[comp > 0] = a
                moved += 1
        if moved:
            self._runs = None
        return moved

    def _own_wall_cols(self, xs, ys, g, min_len):
        """
        Число столбцов xs, где сразу под куском (полоса стены начинается
        не ниже ys + g) идет сплошная стена длиной не меньше min_len.
        """
        H = self.mask.shape[0]
        n = 0
        for xi, y0 in zip(xs.tolist(), ys.tolist()):
            col = self.mask[y0:min(y0 + g + min_len, H), xi]
            w = col == WALL_ID
            if not w[:g].any():
                continue
            k0 = int(np.argmax(w))
            if k0 + min_len <= len(col) and w[k0:k0 + min_len].all():
                n += 1
        return n

    def ground_view(self):
        """Маска просвечивания с флагом земли GROUND_FLAG (для bridge_gaps)."""
        return self.bleed_mask

    def label_view(self):
        """Подписи как IdMask — без отдельного массива на всю область."""
        return IdMask(self.mask, LABEL_ID)

    def wall_view(self):
        """Стены как IdMask — без отдельного массива на всю область."""
        return IdMask(self.mask, WALL_ID)

    def label_mask(self):
        """Маска (0/255) подписей, иконок и ореолов — для заращивания."""
        # без np.where(..., 255, 0): он создает временный массив по 8 байт
        # на пиксель (сотни мегабайт на большой области)
        m = _eq_u8(self.mask, LABEL_ID)
        m *= np.uint8(255)
        return m

    def wall_mask(self):
        """Маска (0/255) пикселей стен зданий."""
        m = _eq_u8(self.mask, WALL_ID)
        m *= np.uint8(255)
        return m


# ----------------------------------------------------------------------
# Морфология, контуры, полигоны
# ----------------------------------------------------------------------

def clean_mask(mask, label_radius=10, allowed=None, inplace=False):
    """
    Морфологическая чистка.

    label_radius — радиус «заращивания» подписей в пикселях. Номера домов
    и иконки рисуются поверх зданий и выгрызают маску; закрытие
    эллиптическим ядром 2r+1 затягивает эти вырезы.

    allowed — бинарная маска пикселей подписей/иконок. Если задана,
    заращивание разрешено только по исходным пикселям здания и пикселям
    подписей: обычный фон не затягивается, поэтому вогнутые углы зданий
    не заплывают, а соседние здания не склеиваются через двор.
    """
    small = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    # inplace=True: результат пишется в mask. Морфология идет полосами
    # (_strip_morph), поэтому в памяти нет ни одной лишней маски на всю
    # область. Закрытие ограничено: добавлять пиксели можно только на
    # месте подписей (allowed), так тонкие разделители между соседними
    # зданиями и вогнутые углы не затягиваются.
    m = mask if inplace else mask.copy()

    def rclose(kernel, iterations):
        _strip_morph(m, cv2.MORPH_CLOSE, kernel, iterations, allowed)

    # открытие убирает антиалиасные ниточки (заборы, обводки)
    _strip_morph(m, cv2.MORPH_OPEN, small)
    rclose(small, 2)
    if label_radius > 0:
        k = 2 * label_radius + 1
        big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        rclose(big, 1)
        # сгладить рваную границу после ограничения
        rclose(small, 2)
        _strip_morph(m, cv2.MORPH_OPEN, small)
    else:
        rclose(small, 3)
    return m


def _clamped_part(mask, roi, y0, y1, x0, x1, reach):
    """
    Часть блока подписи roi (рамка y0:y1, x0:x1 в mask), зажатая крышей:
    пиксели, у которых крыша есть и слева, и справа в той же строке или
    и сверху, и снизу в том же столбце (не дальше reach от рамки).

    Значок подъезда Яндекс ставит на боковую стену у края крыши, а текст
    «подъезд 1 / кв. 1–36» — на крышу. Блок подписи объединяет их, и
    если вливать его целиком, значок, торчащий через стену на фон, дает
    шип наружу, а ряд значков уводит за край всю сторону крыши. Снаружи
    от значка крыши нет ни в строке, ни в столбце — он не вливается и
    остается подписью. Надписи посреди крыши и полосы подписей между
    кусками крыши зажаты с двух сторон и вливаются как раньше.
    """
    H, W = mask.shape
    a0, b0 = max(y0 - reach, 0), max(x0 - reach, 0)
    a1, b1 = min(y1 + reach, H), min(x1 + reach, W)
    win = mask[a0:a1, b0:b1] > 0
    oy, ox = y0 - a0, x0 - b0
    h, w = roi.shape
    # крыша в строке левее/правее и в столбце выше/ниже каждого пикселя:
    # накопленное «или» по направлениям (маленькая рамка — дешево)
    left = np.logical_or.accumulate(win, axis=1)
    right = np.logical_or.accumulate(win[:, ::-1], axis=1)[:, ::-1]
    up = np.logical_or.accumulate(win, axis=0)
    down = np.logical_or.accumulate(win[::-1], axis=0)[::-1]
    sl = (slice(oy, oy + h), slice(ox, ox + w))
    clamped = (left[sl] & right[sl]) | (up[sl] & down[sl])
    return (roi > 0) & clamped


def absorb_labels(mask, label, min_contact=0.55, max_comp=150000,
                  cancel_cb=None, inplace=False):
    """
    Вливает в маску здания компоненты подписи, плотно окруженные крышей.

    Ряды подписей («Аптека», «Медцентр», «Мята» друг под другом) режут
    здание на горизонтальные полосы, которые не перекрыть радиусом
    заращивания. Если кайма компоненты подписи на min_contact и больше
    лежит на пикселях здания — она зажата между кусками крыши и
    поглощается. Названия улиц и подписи на фоне так не проходят:
    их кайма лежит на фоне.
    """
    # Компоненты подписей берутся как внешние контуры, и каждая
    # проверяется в своей рамке: карта номеров на всю область (2 байта на
    # пиксель) и маска касаний (1 байт) больше не строятся
    # Буквы, слова и строки одной надписи («подъезд 4 / кв. 99–134» со
    # значком) — отдельные кусочки, и у каждого кайма наполовину лежит на
    # соседних буквах, а не на крыше. Поэтому кусочки, стоящие ближе 4 px
    # друг к другу, объединяются в один блок надписи
    merged = _full(label)
    if merged is label:
        merged = merged.copy()    # чужой массив не портим
    # расширение полосами, на месте — без второй маски на всю область
    _strip_morph(merged, cv2.MORPH_DILATE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    del merged
    k = np.ones((3, 3), np.uint8)
    H, W = mask.shape
    add = []   # изменения копятся и вносятся в конце: проверки идут по
               # исходной маске, поэтому можно писать прямо в нее
    for n_done, c in enumerate(cnts):
        _tick(cancel_cb, n_done, 256)
        x, y, w, h = cv2.boundingRect(c)
        # крупные сети подписей (пунктиры дорожек, штриховки) — это не
        # надпись на крыше; отсекаем до того, как рисовать их в памяти
        if w * h < 30 or cv2.contourArea(c) > max_comp:
            continue
        x0, y0 = max(x - 2, 0), max(y - 2, 0)
        x1, y1 = min(x + w + 2, W), min(y + h + 2, H)
        sub = mask[y0:y1, x0:x1]
        # подписи улиц и прочие надписи на фоне сразу отпадают
        if not sub.any():
            continue
        # компонента подписи берется вместе с промежутками между буквами:
        # сглаженные края букв не попадают ни в подпись, ни в крышу, и
        # если считать их «фоном», кайма надписи из двух строк почти
        # наполовину лежит не на крыше — и надпись не вливалась
        roi = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.drawContours(roi, [c - np.array([[x0, y0]])], -1, 1, -1)
        area = int(roi.sum())
        if area < 30 or area > max_comp:
            continue
        ring = (cv2.dilate(roi, k) > 0) & (roi == 0)
        ring_n = int(ring.sum())
        if ring_n == 0:
            continue
        contact = float((sub[ring] > 0).sum()) / ring_n
        if contact >= min_contact:
            roi = _clamped_part(mask, roi, y0, y1, x0, x1, max(w, h) + 8)
            if roi.any():
                add.append((y0, y1, x0, x1, roi))
    out = mask if inplace else mask.copy()
    for y0, y1, x0, x1, roi in add:
        out[y0:y1, x0:x1][roi > 0] = 255
    return out


def _gap_runs(r, max_gap):
    """
    Отрезки фона в строках r (крыша — ненулевые) длиной не больше max_gap
    с крышей с обеих сторон: массивы (строка, начало, конец не
    включительно).
    """
    h, w = r.shape
    pad = np.zeros((h, w + 2), np.int8)
    pad[:, 1:-1] = r > 0
    d = pad[:, 1:] - pad[:, :-1]
    del pad
    # конец крыши (-1) — начало щели, начало крыши (+1) — ее конец.
    # Переходы в строке чередуются (+1, -1, +1, ...): щель — это -1,
    # за которой в той же строке идет +1. Один проход nonzero по полосе
    nz = np.flatnonzero(d)
    if len(nz) < 2:
        e = np.zeros(0, np.int64)
        return e, e, e
    val = d.ravel()[nz]
    del d
    row = nz // (w + 1)
    st = (val[:-1] == -1) & (row[1:] == row[:-1])
    i = np.flatnonzero(st)
    ys = row[i]
    xs = nz[i] - ys * (w + 1)
    xe = nz[i + 1] - ys * (w + 1)
    ok = (xe - xs) <= max_gap
    return ys[ok], xs[ok], xe[ok]


def bridge_gaps(mask, ids, max_gap, min_len, rows=512, ground=None):
    """
    Сшивает узкие (не шире max_gap) проемы фона между кусками крыши одной
    категории — по строкам и по столбцам.

    Плоская крыша стилобата (подземной парковки) с газонами и дорожками:
    дорожки другого цвета режут крышу на десятки кусков-«лепестков», и
    правило узких щелей их не лечит — оно работает внутри одного контура,
    а здесь каждый кусок — отдельный контур. Без сшивки у внутренних
    кусков нет стены под краем, и они выходили «зданиями» без сдвига.

    Проем сшивается, только если в нем нет крыш других категорий (не
    больше 2 пикселей — сглаженная осевая) и почти нет стены (ids — маска
    номеров; стены вместе с чужими пикселями не больше 30% отрезка —
    кромки и пунктирная осевая дорожки): между отдельными домами
    в застройке видна полоса стены. Проем должен тянуться не меньше
    min_len (дорожка), короткие перемычки не сшиваются.
    ground — маска с флагом GROUND_FLAG (MaskBuilder.ground_view): земли
    (фон карты, подложки, газоны) в проеме тоже не больше 30% вместе со
    стеной. Между отдельными домами — земля, обычно без стены (у боковых
    сторон стен в псевдо-3D не видно), и без этого условия соседние дома
    через узкий проход склеивались; дорожки на крыше стилобата —
    собственного цвета, не цвета земли.
    mask (0/255) меняется на месте; память — полосами по rows строк.
    """
    H, W = mask.shape
    max_gap = int(max_gap)
    if max_gap < 2:
        return mask
    k_len = max(int(min_len), 3)
    # отрезки не длиннее thin_len — тонкие линии (см. ниже). Линии
    # Яндекс рисует постоянной толщиной в пикселях тайла (на зуме 21 —
    # ~19 px белого и 1-2 px серой обводки с каждой стороны), поэтому
    # порог в пикселях, но не больше 3/4 ширины прохода между домами
    thin_len = min(26, int(0.75 * max_gap))
    offs = np.arange(max_gap)
    for axis in (0, 1):
        n = H if axis == 0 else W
        for a in range(0, n, rows):
            b = min(a + rows, n)
            # отрезки ищутся вдоль строк полосы (для столбцов — по
            # транспонированной полосе маски категории)
            r = (mask[a:b] if axis == 0
                 else cv2.transpose(np.ascontiguousarray(mask[:, a:b])))
            if not cv2.countNonZero(r):
                continue
            h, w = r.shape
            yy, x0, x1 = _gap_runs(r, max_gap)
            if not len(yy):
                continue
            # цвета отрезка — выборкой из маски номеров (отрезки короткие),
            # без промежуточных масок на всю полосу
            length = x1 - x0
            xi = np.minimum(x0[:, None] + offs[None, :], w - 1)
            valid = offs[None, :] < length[:, None]
            if axis == 0:
                v = ids[(a + yy)[:, None], xi]
            else:
                v = ids[xi, (a + yy)[:, None]]
            is_wall = (v == WALL_ID) & valid
            other = valid & ~is_wall & (v != 0) & (v != LABEL_ID)
            del v
            if ground is not None:
                if axis == 0:
                    gv = ground[(a + yy)[:, None], xi]
                else:
                    gv = ground[xi, (a + yy)[:, None]]
                # Тонкая линия почти цвета земли (пешеходная дорожка —
                # Яндекс рисует ее поверх зданий полупрозрачной белой
                # линией с серой обводкой, LINE_FLAG) землей между домами
                # не считается: линия с обводкой — около 1 м. Точный цвет
                # земли считается всегда: соседние дома бывают ближе 1 м
                # друг к другу, и между ними — фон карты. Иначе такая
                # линия резала крышу промздания на осколки без стены
                wide = (length > thin_len)[:, None]
                is_wall |= (((gv == GROUND_FLAG) | ((gv == LINE_FLAG) & wide))
                            & valid)
                del gv, wide
            del xi
            n_wall = is_wall.sum(1)
            n_other = other.sum(1)
            del is_wall, other, valid
            good = ((10 * (n_wall + n_other) <= 3 * length)
                    & (n_other <= 2))
            if not good.any():
                continue
            yy, x0, x1 = yy[good], x0[good], x1[good]
            marks = np.zeros((h, w + 1), np.int8)
            marks[yy, x0] = 1
            marks[yy, x1] = -1
            f = np.cumsum(marks[:, :w], axis=1, dtype=np.int8).view(np.uint8)
            del marks
            # дорожка тянется поперек отрезков: отрезки соседних строк
            # складываются в полосу длиной не меньше min_len. Одиночные
            # короткие перемычки (сглаженные края, углы) отбрасываются
            # (полоса местами прерывается — строки, где отрезок не
            # прошел проверку, — разрывы до 4 строк затягиваются)
            cv2.morphologyEx(f, cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8),
                             dst=f)
            cv2.bitwise_and(f, cv2.bitwise_not(r), dst=f)
            del r
            n_c, lbl, st, _ = cv2.connectedComponentsWithStats(f, 8)
            short = np.flatnonzero(st[1:, cv2.CC_STAT_HEIGHT] < k_len) + 1
            if len(short) == n_c - 1:
                continue
            # короткие куски стираются в своих рамках (их немного и они
            # маленькие) — без выборки по карте номеров на всю полосу
            for i in short:
                x, y, cw, ch = st[i, :4]
                sub = f[y:y + ch, x:x + cw]
                sub[lbl[y:y + ch, x:x + cw] == i] = 0
            del lbl
            f *= np.uint8(255)
            if axis == 0:
                cv2.max(mask[a:b], f, dst=mask[a:b])
            else:
                dst = mask[:, a:b]
                np.maximum(dst, cv2.transpose(f), out=dst)
            del f
    return mask


def _mouth_share(pad, roi_hull, oy, ox):
    """
    Доля границы куска (pad — кусок с рамкой в 1 пиксель), которая
    выходит наружу выпуклой оболочки, а не упирается в крышу.
    oy, ox — положение левого верхнего угла pad в координатах roi_hull.
    """
    ring = (cv2.dilate(pad, np.ones((3, 3), np.uint8)) > 0) & (pad == 0)
    ph, pw = pad.shape
    hull_local = np.zeros((ph, pw), dtype=bool)
    H, W = roi_hull.shape
    y0, x0 = max(oy, 0), max(ox, 0)
    y1, x1 = min(oy + ph, H), min(ox + pw, W)
    if y1 > y0 and x1 > x0:
        hull_local[y0 - oy:y1 - oy, x0 - ox:x1 - ox] = \
            roi_hull[y0:y1, x0:x1] > 0
    n_ring = int(ring.sum())
    if n_ring == 0:
        return 1.0
    return float((ring & ~hull_local).sum()) / n_ring


def heal_label_bites(mask, label, wall=None, max_bg_share=0.35,
                     max_wall_edge=0.50, slit_px=0.0, cancel_cb=None,
                     inplace=False):
    """
    Лечит вырезы в контуре через выпуклую оболочку.

    Узкие щели (уже slit_px по диаметру вписанной окружности)
    заполняются всегда, что бы в них ни было: тропинка под крышей,
    сглаженные края букв на кромке крыши. Таких узких выемок у
    настоящих зданий на карте нет, а широкие (дворы, Г-образные углы)
    это правило не трогает.

    Остальные вырезы — по признакам подписи:

    Для каждого контура берутся куски, которых не хватает до его выпуклой
    оболочки. Кусок заполняется при двух условиях сразу:
    1) доля обычного фона в нем не выше max_bg_share (фон — все, что
       не подпись и не стена);
    2) полоса куска, прилегающая к крыше, состоит не из стены,
       а из подписи/ореола (доля стены < max_wall_edge).
    Настоящий вырез прогрызен текстом прямо в крыше — вдоль крыши в нем
    лежит текст. Вогнутый угол здания отделен от крыши полосой стен
    (Яндекс рисует стену вдоль кромки крыши), поэтому у него
    приграничная полоса стенная — угол не заливается.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    # контуры уже найдены, дальше mask не читается — можно писать в нее
    out = mask if inplace else mask.copy()
    # подписи расширяются на 1 px (антиалиасная кайма букв не должна
    # считаться фоном) — локально в рамке куска, а не на всю область
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    LH, LW = label.shape

    def label_window(y0, y1, x0, x1):
        a0, b0 = max(y0 - 1, 0), max(x0 - 1, 0)
        a1, b1 = min(y1 + 1, LH), min(x1 + 1, LW)
        d = cv2.dilate(label[a0:a1, b0:b1], k3)
        return d[y0 - a0:y0 - a0 + (y1 - y0), x0 - b0:x0 - b0 + (x1 - x0)]
    for n_done, cnt in enumerate(contours):
        _tick(cancel_cb, n_done, 32)
        if cv2.contourArea(cnt) < 50 or len(cnt) < 4:
            continue
        hull = cv2.convexHull(cnt)
        x, y, w, h = cv2.boundingRect(hull)
        shift = np.array([[x, y]])
        # Недостающие до оболочки куски (оболочка минус контур) находятся
        # как внешние контуры, а не картой номеров: у больших кварталов
        # рамка — десятки миллионов пикселей, 32-битная карта номеров
        # занимала по 4 байта на каждый
        roi_cnt = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(roi_cnt, [cnt - shift], -1, 255, -1)
        roi_hull = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(roi_hull, [hull - shift], -1, 255, -1)
        diff = cv2.bitwise_and(roi_hull, cv2.bitwise_not(roi_cnt))
        pieces, _ = cv2.findContours(diff, cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_NONE)
        del diff
        if not pieces:
            continue
        k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        RH, RW = roi_cnt.shape

        def roof_zone(cy, ch, cx, cw):
            """Окрестность крыши (2 px) в рамке куска — локально, без
            маски на всю рамку здания."""
            a0, b0 = max(cy - 2, 0), max(cx - 2, 0)
            a1, b1 = min(cy + ch + 2, RH), min(cx + cw + 2, RW)
            z = cv2.dilate(roi_cnt[a0:a1, b0:b1], k5) > 0
            return z[cy - a0:cy - a0 + ch, cx - b0:cx - b0 + cw]

        for pc in pieces:
            cx, cy, cw, ch = cv2.boundingRect(pc)
            comp = np.zeros((ch, cw), np.uint8)
            cv2.drawContours(comp, [pc - np.array([[cx, cy]])], -1, 1, -1)
            comp = ((comp > 0) & (roi_hull[cy:cy + ch, cx:cx + cw] > 0)
                    & (roi_cnt[cy:cy + ch, cx:cx + cw] == 0))
            carea = int(comp.sum())
            if carea == 0:
                continue
            # каждый кусок — в своей маленькой рамке, а не во всей
            # рамке здания: у больших агломераций это в разы быстрее
            gys, gxs = slice(y + cy, y + cy + ch), slice(x + cx, x + cx + cw)
            sub_label = label_window(y + cy, y + cy + ch, x + cx, x + cx + cw)
            sub_wall = wall[gys, gxs] if wall is not None else None
            lab_cnt = int((sub_label[comp] > 0).sum())
            wall_cnt = (int((sub_wall[comp] > 0).sum())
                        if sub_wall is not None else 0)
            bg_cnt = int(carea) - lab_cnt - wall_cnt
            if slit_px > 0:
                # Узкая щель (тропинка или дорога под крышей, края букв)
                # заполняется. Отличить ее от тонкого треугольника у
                # ступеньки можно по форме: у щели наружу открыто только
                # узкое «горло», а у треугольника наружу смотрит вся его
                # длинная сторона (около половины границы).
                pad = np.pad(comp.astype(np.uint8), 1)
                width = 2.0 * float(cv2.distanceTransform(
                    pad, cv2.DIST_L2, 3).max())
                if width <= slit_px and _mouth_share(
                        pad, roi_hull, cy - 1, cx - 1) <= 0.35:
                    out[gys, gxs][comp] = 255
                    continue
            if bg_cnt > max_bg_share * carea:
                continue
            # Кусок почти без подписи — не вырез от подписи, а вогнутость
            # самого здания: уступ, выстланный стеной, со скошенной
            # стороной (земля вдоль косой кромки крыши разбавляет полосу
            # «вдоль крыши», и проверка стены ниже ее пропускает). Такой
            # кусок заливался треугольником через стену и газон.
            if lab_cnt < 0.05 * carea:
                continue
            # полоса куска вдоль крыши: стена там или подпись?
            near = comp & roof_zone(cy, ch, cx, cw)
            n_near = int(near.sum())
            if n_near == 0:
                continue  # кусок вообще не касается крыши
            # Если кусок больше чем наполовину — подпись и значок, это
            # вырез от подписи, даже когда значок стоит на кромке крыши и
            # половина каймы лежит на стене. Проверка «вдоль крыши стена»
            # нужна только для кусков, где подписи мало: это настоящие
            # вогнутые углы зданий, выстланные стенами.
            if sub_wall is not None and lab_cnt < 0.5 * carea:
                wall_edge = float((sub_wall[near] > 0).sum()) / n_near
                if wall_edge > max_wall_edge:
                    continue  # отделен от крыши стеной — это угол
            out[gys, gxs][comp] = 255
    return out


def _dominant_angle(pts):
    """
    Доминирующее направление ребер полигона (взвешенное длинами,
    с периодом 90°). Устойчиво к скругленным морфологией углам,
    в отличие от угла minAreaRect.
    """
    pts = np.asarray(pts, dtype=np.float64)
    d = np.roll(pts, -1, axis=0) - pts
    lens = np.hypot(d[:, 0], d[:, 1])
    if lens.sum() <= 0:
        return None
    ang = np.arctan2(d[:, 1], d[:, 0])
    vx = float((lens * np.cos(4 * ang)).sum())
    vy = float((lens * np.sin(4 * ang)).sum())
    if vx == 0 and vy == 0:
        return None
    return math.atan2(vy, vx) / 4.0


def _oriented_box(cnt):
    """Прямоугольник, выровненный по доминирующему направлению ребер."""
    pts = cv2.approxPolyDP(cnt, 2.0, True)[:, 0].astype(np.float64)
    ang = _dominant_angle(pts)
    if ang is None:
        return cv2.boxPoints(cv2.minAreaRect(cnt))
    c, s = math.cos(-ang), math.sin(-ang)
    rot = np.array([[c, -s], [s, c]])
    ctr = pts.mean(axis=0)
    rp = (pts - ctr) @ rot.T
    x0, y0 = rp.min(axis=0)
    x1, y1 = rp.max(axis=0)
    box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    back = np.array([[math.cos(ang), -math.sin(ang)],
                     [math.sin(ang), math.cos(ang)]])
    return box @ back.T + ctr


def _orthogonalize(pts, angle_tol=20.0, min_share=0.75):
    """
    Спрямляет полигон до прямых углов (как у зданий), если большинство
    его ребер идет вдоль двух перпендикулярных направлений.
    Возвращает новый массив точек или None, если форма не прямоугольная
    по характеру (например, скошенная крыша) или результат вырожден.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 4:
        return None
    rect = cv2.minAreaRect(pts.astype(np.float32))
    ang = _dominant_angle(pts)
    if ang is None:
        ang = np.deg2rad(rect[2])
    ctr = np.array(rect[0])
    c, s = np.cos(-ang), np.sin(-ang)
    rot = np.array([[c, -s], [s, c]])
    rp = (pts - ctr) @ rot.T

    edges = np.roll(rp, -1, axis=0) - rp
    lens = np.hypot(edges[:, 0], edges[:, 1])
    total = lens.sum()
    if total <= 0:
        return None
    # доля периметра вдоль осей
    ax = np.abs(np.rad2deg(np.arctan2(edges[:, 1], edges[:, 0]))) % 90.0
    dev = np.minimum(ax, 90.0 - ax)
    if lens[dev <= angle_tol].sum() / total < min_share:
        return None

    # группируем последовательные ребра одного направления
    groups = []  # (направление, координата, суммарная длина)
    n = len(rp)
    for i in range(n):
        p0, p1 = rp[i], rp[(i + 1) % n]
        horiz = abs(edges[i][0]) >= abs(edges[i][1])
        coord = (p0[1] + p1[1]) / 2 if horiz else (p0[0] + p1[0]) / 2
        w = lens[i]
        if w == 0:
            continue
        if groups and groups[-1][0] == horiz:
            d, cc, ww = groups[-1]
            groups[-1] = (d, (cc * ww + coord * w) / (ww + w), ww + w)
        else:
            groups.append((horiz, coord, w))
    if len(groups) >= 2 and groups[0][0] == groups[-1][0]:
        d, cc, ww = groups.pop()
        d0, c0, w0 = groups[0]
        groups[0] = (d0, (c0 * w0 + cc * ww) / (w0 + ww), w0 + ww)
    if len(groups) < 4 or len(groups) % 2 == 1:
        return None

    verts = []
    for i in range(len(groups)):
        h1, c1, _ = groups[i]
        h2, c2, _ = groups[(i + 1) % len(groups)]
        if h1 == h2:
            return None
        verts.append((c2, c1) if h1 else (c1, c2))
    verts = np.array(verts, dtype=np.float64)

    area_new = abs(cv2.contourArea(verts.astype(np.float32)))
    area_old = abs(cv2.contourArea(rp.astype(np.float32)))
    if area_old <= 0 or not 0.5 <= area_new / area_old <= 1.6:
        return None

    back = np.array([[np.cos(ang), -np.sin(ang)],
                     [np.sin(ang), np.cos(ang)]])
    return verts @ back.T + ctr


def fill_small_holes(mask, min_area, inplace=False, label=None,
                     label_share=0.5, thin_px=0):
    """
    Заполняет внутренние дыры, если это не настоящий двор.

    Без label: дыры меньше 1/3 площади контура заливаются (как раньше).
    С label (маска подписей): заливаются только мелкие дыры (меньше
    min_area) и дыры, которые больше чем на label_share состоят из
    подписей и значков. Дворы и световые колодцы (земля, газон, стены)
    остаются дырами — в плотной застройке (Петербург) иначе целый квартал
    становился одной сплошной крышей.
    Используется иерархия контуров — быстро на больших областях.
    """
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    # inplace: контуры уже найдены, маску можно перерисовать на месте
    filled = mask if inplace else np.empty_like(mask)
    filled[:] = 0
    if hierarchy is None:
        return filled
    hierarchy = hierarchy[0]

    def is_thin_hole(cnt):
        """Дыра-полоска (дорожка или проход, нарисованные поверх крыши)
        уже thin_px — это не двор."""
        if thin_px <= 0:
            return False
        x, y, w, h = cv2.boundingRect(cnt)
        hole = np.zeros((h + 2, w + 2), np.uint8)
        cv2.drawContours(hole, [cnt - np.array([[x - 1, y - 1]])], -1, 1, -1)
        return 2.0 * float(cv2.distanceTransform(
            hole, cv2.DIST_L2, 3).max()) < thin_px

    def is_label_hole(cnt):
        x, y, w, h = cv2.boundingRect(cnt)
        hole = np.zeros((h, w), np.uint8)
        cv2.drawContours(hole, [cnt - np.array([[x, y]])], -1, 1, -1)
        n = int(hole.sum())
        if n == 0:
            return True
        lab = np.asarray(label[y:y + h, x:x + w]) > 0
        return float((lab & (hole > 0)).sum()) / n > label_share

    for i, cnt in enumerate(contours):
        if hierarchy[i][3] != -1:      # это дыра, а не внешний контур
            continue
        area = cv2.contourArea(cnt)
        if area <= min_area:
            continue
        cv2.drawContours(filled, [cnt], -1, 255, -1)  # заливаем целиком
        child = hierarchy[i][2]
        while child != -1:             # возвращаем настоящие дыры
            ca = cv2.contourArea(contours[child])
            if label is None:
                keep = ca >= area / 3.0
            else:
                keep = (ca >= min_area and not is_label_hole(contours[child])
                        and not is_thin_hole(contours[child]))
            if keep:
                cv2.drawContours(filled, [contours[child]], -1, 0, -1)
            child = hierarchy[child][0]
    return filled


def _n_acute(pts, max_deg=26.0):
    """Число острых вершин (угол меньше max_deg) у кольца."""
    pts = np.asarray(pts, np.float64)
    a = np.roll(pts, 1, axis=0) - pts
    b = np.roll(pts, -1, axis=0) - pts
    na = np.hypot(a[:, 0], a[:, 1])
    nb = np.hypot(b[:, 0], b[:, 1])
    cos = (a * b).sum(axis=1) / (na * nb + 1e-9)
    return int((cos > math.cos(math.radians(max_deg))).sum())


def _snap_to_axes(pts, angle_tol=12.0, chamfer=0.0, short_len=0.0,
                  short_tol=25.0, max_move=None, jog=0.0, ang=None):
    """
    Частичная ортогонализация для зданий, которые не спрямляются целиком
    (косой эркер, скошенный торец, угол не 90°): ребра, отклоняющиеся
    от главного направления меньше чем на angle_tol, поворачиваются
    точно вдоль осей вокруг своей середины, косые ребра остаются как
    есть. Вершины — пересечения соседних прямых. Короткие косые ребра
    (до chamfer) между двумя перпендикулярными осевыми — это срезанный
    упрощением угол, они убираются. Короткие ребра (до short_len)
    спрямляются с большим допуском short_tol: у ступеньки высотой 1–2 м
    вершины упрощения ложатся на скругленные открытием углы, и ее
    боковая сторона выходит наклоненной на 15–20°. Настоящие косые
    ребра зданий (45°, эркеры) круче. Длинное ребро спрямляется, только
    если его концы сдвигаются не больше max_move: у зданий с углами
    не ровно 90° длинная сторона на 1–2° отличается от главного
    направления, и ее поворот увел бы концы на десятки пикселей.
    Мелкий зубец из косых ребер (не глубже jog) между двумя частями
    одной осевой стороны — след подписи или значка на кромке крыши
    (треугольных выемок у зданий не бывает): косые ребра убираются,
    сторона идет прямо. ang — главное направление извне (оси здания,
    к которому относится кусок), иначе — по самим ребрам. Возвращает
    точки или None.
    """
    pts = np.asarray(pts, np.float64)
    if len(pts) < 4:
        return None
    if ang is None:
        ang = _dominant_angle(pts)
    if ang is None:
        return None
    axes = (np.array([math.cos(ang), math.sin(ang)]),
            np.array([-math.sin(ang), math.cos(ang)]))
    # прямая: [точка, направление, ось (0/1) или -1 для косой, длина]
    lines = []
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        v = b - a
        ln = float(np.hypot(*v))
        if ln < 1e-6:
            continue
        u = v / ln
        axis = -1
        tol = short_tol if ln <= short_len else angle_tol
        for k, e in enumerate(axes):
            cos_d = abs(float(u @ e))
            sin_d = math.sqrt(max(0.0, 1.0 - cos_d * cos_d))
            if cos_d >= math.cos(math.radians(tol)) and (
                    ln <= short_len or max_move is None
                    or 0.5 * ln * sin_d <= max_move):
                axis = k
                u = e if u @ e > 0 else -e
        lines.append([(a + b) / 2, u, axis, ln, a, b])

    def same(p, q):
        return p[2] >= 0 and p[2] == q[2]

    changed = True
    while changed and len(lines) >= 3:
        changed = False
        # соседние осевые прямые одного направления — одна сторона
        # (смещение по нормали усредняется с весом длины)
        for i in range(len(lines)):
            p, q = lines[i], lines[(i + 1) % len(lines)]
            if same(p, q) and len(lines) > 3:
                w = p[3] + q[3]
                nrm = np.array([-p[1][1], p[1][0]])
                off = (float(p[0] @ nrm) * p[3] + float(q[0] @ nrm) * q[3]) / w
                mid = (p[0] * p[3] + q[0] * q[3]) / w
                mid = mid + (off - float(mid @ nrm)) * nrm
                lines[i] = [mid, p[1], p[2], w, p[4], q[5]]
                del lines[(i + 1) % len(lines)]
                changed = True
                break
        if changed:
            continue
        if jog > 0:
            m = len(lines)
            for i in range(m):
                p = lines[i]
                if m <= 4:
                    break
                nrm = np.array([-p[1][1], p[1][0]])
                for k in (1, 2, 3):
                    if k + 2 > m - 2:
                        break
                    q = lines[(i + k + 1) % m]
                    mids = [lines[(i + j) % m] for j in range(1, k + 1)]
                    # части одной стороны: почти одно направление (< 4°)
                    # и почти одна прямая
                    if (float(p[1] @ q[1]) < math.cos(math.radians(4.0))
                            or abs(float((q[0] - p[0]) @ nrm)) > 0.5 * jog):
                        continue
                    depth = max(abs(float((pt - p[0]) @ nrm))
                                for t in mids for pt in (t[4], t[5]))
                    # ребро вдоль стороны среди косых — это плоский
                    # выступ (эркер, ризалит), а не зубец от значка
                    if depth > jog or any(
                            abs(float(t[1] @ p[1])) > math.cos(
                                math.radians(10.0)) for t in mids):
                        break
                    if same(p, q):
                        u = p[1]
                        w = p[3] + q[3]
                        nn = np.array([-u[1], u[0]])
                        off = (float(p[0] @ nn) * p[3]
                               + float(q[0] @ nn) * q[3]) / w
                        mid = (p[0] * p[3] + q[0] * q[3]) / w
                        mid = mid + (off - float(mid @ nn)) * nn
                    else:
                        v = q[5] - p[4]
                        w = float(np.hypot(*v))
                        if w < 1e-6:
                            break
                        u = v / w
                        mid = (p[4] + q[5]) / 2
                    lines[i] = [mid, u, p[2] if same(p, q) else -1, w,
                                p[4], q[5]]
                    for j in sorted(((i + j) % m for j in range(1, k + 2)),
                                    reverse=True):
                        del lines[j]
                    changed = True
                    break
                if changed:
                    break
            if changed:
                continue
        if chamfer > 0:
            for i in range(len(lines)):
                p = lines[i - 1]
                q = lines[i]
                r = lines[(i + 1) % len(lines)]
                if (q[2] < 0 and q[3] <= chamfer and p[2] >= 0
                        and r[2] >= 0 and p[2] != r[2] and len(lines) > 4):
                    del lines[i]
                    changed = True
                    break
    if len(lines) < 3:
        return None
    out = []
    m = len(lines)
    for i in range(m):
        p, q = lines[i], lines[(i + 1) % m]
        d1, d2 = p[1], q[1]
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 0.05:     # почти параллельны (угол < ~3°)
            return None
        w = q[0] - p[0]
        t = (w[0] * d2[1] - w[1] * d2[0]) / den
        out.append(p[0] + t * d1)
    return np.array(out, np.float64)


def _label_fill16(m16, img16, zone16, ang, min_dens):
    """
    Номер дома и значки зума 16 внутри закрытой части здания.

    На зуме 16 номер дома (темно-серые цифры с белым ореолом) или
    плашка POI стоят поверх здания и гасят цвет его категории: силуэт
    закрытой части обрывается по краю цифр, и достройка выходит
    волнистой, а часть за цифрами остается пустым заливом. Пиксели
    подписи в зоне закрытия считаются цветом здания, если они внутри
    прямоугольника (по осям здания, угол ang), охватывающего пиксели
    здания этой части зоны, и здание занимает в нем без подписей не
    меньше min_dens: номер на земле двора окружен фоном, плотность там
    мала, и двор не заливается.

    m16 — маска категории в окне зума 16 (float32, 0/1), img16 — окно
    зума 16 (BGR), zone16 — свободная зона закрытия на сетке зума 16.
    Возвращает m16 (новый массив, если что-то закрашено).
    """
    if ang is None or not zone16.any():
        return m16
    im = img16.astype(np.int16)
    mx = im.max(2)
    lab = ((mx - im.min(2)) >= 80) | ((mx < 200) & (mx > 0))
    # белый ореол вокруг цифр — пиксель вокруг
    lab = (cv2.dilate(lab.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & \
        (m16 == 0)
    if not (lab & zone16).any():
        return m16
    nz, lz = cv2.connectedComponents(zone16.astype(np.uint8), connectivity=8)
    ys, xs = np.mgrid[0:m16.shape[0], 0:m16.shape[1]].astype(np.float32)
    ca, sa = math.cos(ang), math.sin(ang)
    uu, vv = xs * ca + ys * sa, ys * ca - xs * sa
    out = m16
    for i in np.unique(lz[lab & zone16]):
        if i == 0:
            continue
        comp = lz == i
        bl = comp & (m16 > 0)
        if bl.sum() < 6:
            continue
        u, v = uu[bl], vv[bl]
        rect = comp & (uu >= u.min() - 0.5) & (uu <= u.max() + 0.5) & \
            (vv >= v.min() - 0.5) & (vv <= v.max() + 0.5)
        known = int((rect & ~lab).sum())
        if not (rect & lab).any() or known == 0 or \
                (bl & rect).sum() < min_dens * known:
            continue
        # цифра у края прямоугольника выходит за него (за ней — сосед,
        # пикселей здания там нет): берется вся цифра, но не дальше
        # 2 пикселей зума 16 от прямоугольника
        nl, ll = cv2.connectedComponents((lab & comp).astype(np.uint8),
                                         connectivity=8)
        hit = np.zeros(nl, bool)
        hit[np.unique(ll[rect & lab])] = True
        hit[0] = False
        fill = hit[ll] & (cv2.dilate(rect.astype(np.uint8),
                                     np.ones((5, 5), np.uint8)) > 0)
        if out is m16:
            out = m16.copy()
        out[fill] = 1.0
    return out


def _straighten_add(add, own, gap, ang, step_m, min_cells):
    """
    Спрямляет куски достройки по осям здания-владельца.

    Граница достройки там, где нет ни своего фундамента, ни соседа,
    идет по силуэту зума 16: после размытия, закрытия и открытия
    эллипсами углы скруглены радиусом 0.5-2 м, а сторона повторяет
    ступеньки пикселей зума 16 и край цифр номера — на карте это
    «капли» и волны у прямоугольной пристройки. Закрытая часть дома —
    продолжение здания, поэтому ее стороны идут по его осям: контур
    куска упрощается, почти осевые ребра поворачиваются точно по осям
    (ang — угол фундамента-владельца), короткие косые ребра между
    перпендикулярными сторонами (скругленный угол) убираются, мелкие
    волны (не глубже ~0.5 м) спрямляются. Настоящие косые стороны
    (кромка повернутого соседа, скос) длинные — они остаются. Кусок
    меняется, только если спрямленный контур почти совпадает с ним
    (IoU >= 0.85), и только в пределах gap (не на соседях и не на
    своем фундаменте); у своего фундамента полоса шириной ~0.3 м
    остается как была — иначе между ним и спрямленной стороной куска
    могла бы остаться щель.

    add, own, gap — растры окна (bool / uint8), step_m — шаг растра в
    метрах. Возвращает новый растр add (bool).
    """
    if ang is None or not add.any():
        return add
    out = add.copy()
    na, la, st, _ = cv2.connectedComponentsWithStats(add.astype(np.uint8),
                                                     connectivity=8)
    pad = int(math.ceil(3.0 / step_m)) + 2
    hh, ww = add.shape
    r_own = max(1, int(round(0.3 / step_m)))
    # у соседа шире: его сторона может быть повернута на 1-2° к осям
    # владельца, и повернутая по осям сторона куска отошла бы от нее
    # клином до max_move
    r_occ = max(1, int(round(0.6 / step_m)))
    for i in range(1, na):
        if st[i, cv2.CC_STAT_AREA] < max(min_cells, (1.0 / step_m) ** 2):
            continue
        x, y, w, h = st[i, :4]
        y0, y1 = max(y - pad, 0), min(y + h + pad, hh)
        x0, x1 = max(x - pad, 0), min(x + w + pad, ww)
        comp = (la[y0:y1, x0:x1] == i).astype(np.uint8)
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        pts = cv2.approxPolyDP(c, max(1.0, 0.15 / step_m), True)[:, 0]
        if len(pts) < 4:
            continue
        sn = _snap_to_axes(pts.astype(np.float64) + 0.5, angle_tol=12.0,
                           chamfer=2.5 / step_m, short_len=1.5 / step_m,
                           short_tol=30.0, jog=0.5 / step_m,
                           max_move=0.4 / step_m, ang=ang)
        if sn is None or len(sn) < 3 or _ring_self_cross(sn) or \
                np.abs(sn).max() > 4 * max(hh, ww):
            continue
        s_m = np.zeros_like(comp)
        cv2.fillPoly(s_m, [np.round((sn - 0.5) * 16).astype(np.int32)], 1,
                     shift=4)
        inter = int((s_m & comp).sum())
        if inter < 0.85 * int((s_m | comp).sum()):
            continue
        g_w = gap[y0:y1, x0:x1] > 0
        o_w = own[y0:y1, x0:x1] > 0
        keep = (comp > 0) & ((cv2.dilate(
            o_w.astype(np.uint8),
            np.ones((2 * r_own + 1, 2 * r_own + 1), np.uint8)) > 0) |
            (cv2.dilate((~g_w & ~o_w).astype(np.uint8),
                        np.ones((2 * r_occ + 1, 2 * r_occ + 1), np.uint8)) > 0))
        sub = out[y0:y1, x0:x1]
        sub[comp > 0] = False
        sub |= ((s_m > 0) & g_w) | keep
    return out


def _poly_iou(pts_a, pts_b):
    """IoU двух полигонов через растеризацию в общем окне."""
    a = np.asarray(pts_a, dtype=np.float64)
    b = np.asarray(pts_b, dtype=np.float64)
    allp = np.vstack([a, b])
    x0, y0 = np.floor(allp.min(axis=0)) - 1
    x1, y1 = np.ceil(allp.max(axis=0)) + 1
    w, h = int(x1 - x0), int(y1 - y0)
    if w <= 0 or h <= 0 or w * h > 4_000_000:
        return 1.0  # слишком крупно для проверки — не блокируем
    ra = np.zeros((h, w), np.uint8)
    rb = np.zeros((h, w), np.uint8)
    cv2.fillPoly(ra, [(a - [x0, y0]).astype(np.int32)], 1)
    cv2.fillPoly(rb, [(b - [x0, y0]).astype(np.int32)], 1)
    inter = int(np.logical_and(ra, rb).sum())
    union = int(np.logical_or(ra, rb).sum())
    return inter / union if union else 0.0


def _signed_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def grow_polygon(pts, d):
    """
    Раздвигает полигон наружу на d пикселей: каждая сторона сдвигается
    параллельно себе, углы остаются прежними (прямые — прямыми).
    """
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    if d == 0 or n < 3:
        return pts
    sign = 1.0 if _signed_area(pts) > 0 else -1.0
    out = np.empty_like(pts)
    for i in range(n):
        p_prev, p, p_next = pts[i - 1], pts[i], pts[(i + 1) % n]
        e1, e2 = p - p_prev, p_next - p
        l1, l2 = np.hypot(*e1), np.hypot(*e2)
        if l1 == 0 or l2 == 0:
            out[i] = p
            continue
        # внешние нормали сторон (направление зависит от обхода)
        n1 = sign * np.array([e1[1], -e1[0]]) / l1
        n2 = sign * np.array([e2[1], -e2[0]]) / l2
        cos = float(np.dot(n1, n2))
        k = d / max(1.0 + cos, 0.25)   # ограничение для острых углов
        out[i] = p + (n1 + n2) * k
    # если направление нормалей угадано неверно, полигон уменьшится
    if abs(_signed_area(out)) < abs(_signed_area(pts)):
        return grow_polygon(pts[::-1], d)[::-1]
    return out


def _max_deviation(a, b):
    """
    Наибольшее расстояние (в пикселях) между двумя полигонами: от вершин
    a до контура b и от вершин b до контура a. В отличие от совпадения
    по площади, ловит поворот одной стороны: у большого здания поворот
    на несколько градусов почти не меняет площадь, но концы стороны
    уходят на десятки пикселей.
    """
    a = np.asarray(a, np.float64).reshape(-1, 2)
    b = np.asarray(b, np.float64).reshape(-1, 2)
    # Расстояние от точек до ломаной считается векторно (точки — кусками):
    # контур здания — тысячи точек, и pointPolygonTest по одной точке
    # заметно замедлял обработку
    return max(_points_to_ring(a, b), _points_to_ring(b, a))


def _points_to_ring(pts, ring, chunk=2048):
    """Наибольшее из расстояний от точек pts до замкнутой ломаной ring."""
    if len(pts) == 0 or len(ring) == 0:
        return 0.0
    p0 = ring
    seg = np.roll(ring, -1, axis=0) - p0
    l2 = np.maximum((seg ** 2).sum(1), 1e-12)
    best = 0.0
    for i in range(0, len(pts), chunk):
        q = pts[i:i + chunk, None, :] - p0[None, :, :]
        t = np.clip((q * seg[None]).sum(2) / l2[None], 0.0, 1.0)
        dd = ((q - t[..., None] * seg[None]) ** 2).sum(2).min(1)
        best = max(best, float(np.sqrt(dd.max())))
    return best


def _edges_follow_contour(poly, contour, tol):
    """
    Проверяет, что каждая сторона спрямленного полигона идет вдоль
    настоящего края здания, а не повернута относительно него.

    Для каждой стороны берутся точки контура рядом с ней (в средней
    части стороны), и через них проводится прямая устойчивым методом
    (Хьюбер) — отдельные бугорки от подписей и значков на нее почти не
    влияют. Если прямая повернута так, что концы стороны расходятся с
    ней больше чем на tol, стороне «навязан» неправильный угол.
    """
    poly = np.asarray(poly, np.float64)
    pts = np.asarray(contour, np.float64).reshape(-1, 2)
    band = max(3.0 * tol, 12.0)
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        v = b - a
        length = float(np.hypot(*v))
        if length < 4 * tol:
            continue  # короткие стороны (ступеньки) не проверяем
        u = v / length
        rel = pts - a
        t = rel @ u                       # положение вдоль стороны
        dist = rel @ np.array([-u[1], u[0]])  # расстояние от стороны
        # У короткой стороны уступа (40–80 px) полоса отбора шире ее
        # самой: в выборку попадали соседние перпендикулярные ребра и
        # скругленные открытием углы, прямая через них «поворачивалась»,
        # и верное спрямление отбрасывалось. Поэтому полоса не шире
        # четверти стороны (но не уже tol), а у концов отступ не меньше
        # tol — там скругление угла
        bnd = min(band, max(0.25 * length, tol))
        cut = max(0.1 * length, tol)
        sel = (t > cut) & (t < length - cut) & (np.abs(dist) < bnd)
        if sel.sum() < 8:
            continue
        line = cv2.fitLine(pts[sel].astype(np.float32), cv2.DIST_HUBER,
                           0, 0.01, 0.01).ravel()
        d = np.array([line[0], line[1]])
        sin_ang = abs(u[0] * d[1] - u[1] * d[0])
        if length * sin_ang > tol:
            return False
    return True


def wall_height_below(cnt, wall, max_px=2500, max_gap=3, details=False,
                      max_label=80, partial_px=0):
    """
    Высота стены под крышей в пикселях — на столько Яндекс поднял крышу
    над фундаментом (объемная отрисовка: крыша сдвинута строго вверх,
    под ней видна стена).

    Для каждого столбца под нижним краем крыши считается непрерывная
    полоса стены вниз (короткие разрывы до max_gap пикселей — обводка,
    буквы на стене — допускаются). Берется медиана по столбцам: подпись
    на стене или соседнее здание перед стеной сдвигают лишь часть
    столбцов. Если стены почти нигде не видно — 0.

    details=True — возвращает (высота, доля_закрытых): «закрытый» столбец —
    полоса стены упирается не в землю, а в крышу другого здания, стоящего
    впереди (дворы Петербурга, башня на стилобате). Тогда видна только
    верхняя часть стены, и высота — лишь нижняя граница настоящей.
    Стена, уходящая за нижний край области, тоже считается закрытой.
    Определяется, только если wall — IdMask (известна маска номеров).
    details="edge" — третьим значением еще доля столбцов, у которых стена
    дошла до нижнего края области (стена срезана рамкой, а не соседом).
    partial_px > 0 — «частичная стена» мелкого здания: стена видна лишь в
    части столбцов (остальное закрыл низкий сосед впереди), но не меньше
    6 столбцов и 5%, высоты согласованы (межквартильный размах до 3 px) и
    не ниже partial_px (обводка крыши 4-6 px стеной не считается) —
    берется медиана этих столбцов.
    """
    def ret(h, occ=0.0, at_edge=0.0):
        if details == "edge":
            return h, occ, at_edge
        return (h, occ) if details else h

    if wall is None:
        return ret(0.0)
    ids = wall.src if isinstance(wall, IdMask) else None
    x, y, w, h = cv2.boundingRect(cnt)
    H, W = wall.shape
    roof = np.zeros((h, w), np.uint8)
    cv2.drawContours(roof, [cnt - np.array([[x, y]])], -1, 1, -1)
    cols = np.nonzero(roof.any(axis=0))[0]
    if len(cols) == 0:
        return ret(0.0)
    # нижний пиксель крыши в каждом столбце
    bottom = h - 1 - np.argmax(roof[::-1, :], axis=0)
    y_end = min(y + h + max_px, H)
    heights, occluded, at_edge = [], 0, 0
    to_ground = []      # высоты столбцов, где стена дошла до земли
    for c in cols[::max(1, len(cols) // 200)]:   # не больше ~200 столбцов
        gx = x + c
        if gx >= W:
            continue
        y0 = y + bottom[c] + 1
        if ids is not None:
            idc = np.asarray(ids[y0:y_end, gx])
            col = idc == WALL_ID
            lab = idc == LABEL_ID
        else:
            col = wall[y0:y_end, gx] > 0
            lab = None
        if not col.any():
            continue
        # Подписи и значки на стене (номер дома, вывеска) прерывают полосу
        # на десятки пикселей. Если после подписи стена продолжается —
        # это та же стена: пиксели подписи не считаются разрывом (до
        # max_label подряд)
        run, gap, lab_run = 0, 0, 0
        for i, v in enumerate(col):
            if v:
                run, gap, lab_run = i + 1, 0, 0
            elif lab is not None and lab[i] and lab_run < max_label:
                lab_run += 1
            else:
                gap += 1
                if gap > max_gap:
                    break
        if run >= 4:   # 2-3 px — это обводка крыши, а не стена
            heights.append(run)
            if y0 + run >= H - max_gap - 1:
                occluded += 1    # стена уходит за нижний край области
                at_edge += 1
            elif ids is not None:
                # что лежит сразу под полосой стены: крыша другого здания
                # (номер класса) или земля (фон, газон, дорога = 0)
                nxt = ids[y0 + run:min(y0 + run + max_gap + 4, H), gx]
                if len(nxt) and ((nxt > 0) & (nxt < WALL_ID)).sum() > len(nxt) // 2:
                    occluded += 1
                else:
                    to_ground.append(run)
    n_cols = len(cols[::max(1, len(cols) // 200)])
    if len(heights) < max(3, 0.2 * n_cols):
        if not (partial_px > 0 and len(heights) >= 6
                and len(heights) >= 0.05 * n_cols):
            return ret(0.0)
        q1, med, q3 = np.percentile(heights, [25, 50, 75])
        if q3 - q1 > 3 and len(to_ground) >= 3:
            # высоты разные: часть столбцов видна лишь до чужой крыши
            # впереди (короче настоящей). Полную высоту дают столбцы, где
            # стена дошла до земли, — если их высоты согласованы и вместе
            # с такими же по высоте закрытыми их не меньше 6
            g1, gm_, g3 = np.percentile(to_ground, [25, 50, 75])
            if (g3 - g1 <= 3 and sum(abs(v - gm_) <= 3 for v in heights)
                    >= 6):
                q1, med, q3 = g1, gm_, g3
                heights = list(to_ground)
                occluded = 0
                at_edge = 0
        if q3 - q1 > 3 or med < partial_px:
            return ret(0.0)
        return ret(float(med), occluded / len(heights),
                   at_edge / len(heights))
    return ret(float(np.median(heights)), occluded / len(heights),
               at_edge / len(heights))


def _wall_run_down(idc, max_gap=3):
    """
    Длина полосы стены вниз от начала столбца idc (маска номеров): до
    первого разрыва длиннее max_gap пикселей не-стены (подписи на стене
    разрывом не считаются). Возвращает (длина, номер пикселя под полосой).
    """
    n = len(idc)
    k = max_gap + 1
    if not n or not (idc[:k] == WALL_ID).any():
        return 0, 0
    # Разрыв ищется в начале столбца, окно растет вчетверо, пока он не найден:
    # стена обычно короче 256 px, а столбец берется до 2500 px вниз, и
    # проход по всему столбцу на каждый из десятков тысяч столбцов был
    # заметной долей времени. Первое окно из k «плохих» пикселей внутри
    # префикса — оно же первое во всем столбце, результат тот же.
    stop = n
    L = 256
    while True:
        part = idc[:min(L, n)]
        bad = (part != WALL_ID) & (part != LABEL_ID)
        if len(bad) >= k:
            c = np.concatenate(([0], np.cumsum(bad, dtype=np.int32)))
            s = np.flatnonzero(c[k:] - c[:-k] == k)
            if len(s):
                stop = int(s[0])
                break
        if L >= n:
            break
        L *= 4
    wall_px = idc[:stop] == WALL_ID
    w = np.flatnonzero(wall_px)
    if not len(w):
        return 0, 0
    run = int(w[-1]) + 1
    return run, run


def _low_parts(cnt, wall, shift, min_w, min_diff, step=3, max_px=2500,
               hi_ratio=1.5, lo_diff=None, lo_frac=0.25, lo_w=0, holes=None,
               no_high=False):
    """
    Части здания под общей крышей со своей высотой стены.

    Низкие: пристройка того же цвета, слитая с крышей высокого корпуса,
    у которой своя невысокая стена. Сдвиг фундамента мерится один на всю
    крышу (медиана стены по нижней кромке), и низкая пристройка
    опускалась на высоту большого корпуса — съезжала со своего основания
    на землю рядом, фундамент получал «гребенку». Здесь каждый столбец
    крыши (каждый step-й) делится на вертикальные куски крыши; у каждого
    куска своя нижняя кромка и своя стена под ней. Кусок низкий, если
    стена под ним видна целиком (кончается на земле, дальше стены нет),
    не короче 4 px и ниже общего сдвига больше чем на min_diff и больше
    чем вдвое. Куски, срезанные стеной уступа внутри крыши (залитой в
    крышу как терраса), берутся только ниже этой стены: над ней другой
    корпус.

    Высокие: крыло выше основной части (у торгового комплекса длинный
    низкий корпус дает медиану, а стена высокого крыла, перебитая
    вывесками, втрое длиннее). Кусок высокий, если стена под ним видна
    целиком и выше общего сдвига в hi_ratio раз и больше чем на min_diff;
    ширина такой части — не меньше трех min_w: ошибка в эту сторону
    уводит фундамент на землю, поэтому нужна уверенность.

    Невысокие (lo_diff задан): крыльцо, тамбур, крыло на этаж ниже
    корпуса — разница высот 1-4 м, меньше min_diff. Кусок такой, если
    стена видна целиком, ниже общего сдвига больше чем на
    max(lo_diff, lo_frac * сдвиг), сразу под ней нет подписи (стена
    могла продолжаться под ней) и он шире lo_w; измерена должна быть
    большая часть его столбцов. Иначе фундамент крыльца уходил на
    тротуар на разницу высот. Где стена упирается в соседа или
    подпись, кусок не берется — там за стеной не земля.

    Верх высокого
    куска по растру не определить (граница с соседней низкой частью
    того же цвета не видна), поэтому высокая часть не переносится, а
    дотягивается вниз до своего основания (см. _split_footprint).

    no_high — высокие части не искать: у здания, чья стена закрыта
    (wall_min), общий сдвиг — только нижняя граница, и «выше общего»
    ненадежно; низкие и невысокие части (стена видна до земли) — надежны.

    holes — дыры крыши (кольца в пикселях маски), только вместе с lo_diff:
    без них столбец через двор здания шел от нижней кромки вверх через
    землю двора, и кусок захватывал двор.

    Возвращает (x, y, w, h, [(x0, y0, маска части, высота, вид 1/2/3)]) в пикселях
    маски или None. Память: растр крыши здания и растры по выбранным
    столбцам (в step раз уже).
    """
    if not isinstance(wall, IdMask) or shift <= 0:
        return None
    ids = wall.src
    H, W = ids.shape
    x, y, w, h = cv2.boundingRect(cnt)
    if w < min_w:
        return None
    roof = np.zeros((h, w), np.uint8)
    cv2.drawContours(roof, [cnt - np.array([[x, y]])], -1, 1, -1)
    if holes and lo_diff:
        cv2.fillPoly(roof, [np.round((np.asarray(r, np.float64) - [x, y]) * 16)
                            .astype(np.int32) for r in holes], 0, shift=4)
    rs = np.ascontiguousarray(roof[:, ::step])
    del roof
    # нижние кромки кусков: крыша, под которой не крыша
    edge = np.zeros(rs.shape, bool)
    edge[:-1] = (rs[:-1] > 0) & (rs[1:] == 0)
    edge[-1] = rs[-1] > 0
    ws = rs.shape[1]
    lim = 0.5 * shift
    hi_lim = (float("inf") if no_high
              else max(hi_ratio * shift, shift + min_diff))
    lo_lim = (shift - max(lo_diff, lo_frac * shift)) if lo_diff else -1
    win = int(max(16, 3 * min_w))
    y_end = min(y + h + max_px, H)

    def run_at(j, yb):
        gx = x + j * step
        if gx >= W:
            return 0, 0
        return _wall_run_down(np.asarray(ids[y + yb + 1:y_end, gx]))

    if not (edge.sum(axis=0) >= 2).any():
        # у каждого столбца одна нижняя кромка: низких кусков нет (кроме
        # невысоких — крыльцо продолжает крышу вниз), а высокие и
        # невысокие ищутся сначала по редким столбцам — дешево (для
        # невысоких — не реже ~1 м: крыльцо узкое)
        js = range(0, ws, max(1, min(ws // 48, 8) if lo_lim > 0 else ws // 48))

        def hit(r):
            return r >= hi_lim or 4 <= r <= lo_lim
        if not any(hit(run_at(j, int(np.flatnonzero(edge[:, j])[-1]))[0])
                   for j in js if edge[:, j].any()):
            return None
    # 1 — низкий кусок, 2 — высокий, 3 — невысокий
    kind = np.zeros(rs.shape, np.uint8)
    hs = np.zeros(rs.shape, np.uint16)
    for j in range(ws):
        gx = x + j * step
        if gx >= W:
            continue
        ys = np.flatnonzero(edge[:, j])
        if not len(ys):
            continue
        col = rs[:, j]
        idc_roof = None
        starts = np.flatnonzero((col[1:] > 0) & (col[:-1] == 0)) + 1
        if col[0]:
            starts = np.concatenate(([0], starts))
        for yb in ys:
            y0 = y + yb + 1
            run, nxt = run_at(j, yb)
            is_low = 4 <= run <= lim and shift - run >= min_diff
            is_mid = not is_low and 4 <= run <= lo_lim
            if not is_low and not is_mid and run < hi_lim:
                continue
            # под стеной — земля (стена видна целиком): не меньше 8 px
            # без крыш, и дальше стена не продолжается — белая линия
            # дорожки поверх стены высокого корпуса обрывала полосу, и
            # корпус казался низким
            below = np.asarray(ids[y0 + nxt:min(y0 + nxt + win, H), gx])
            if len(below) < 8:
                continue
            b8 = below[:8]
            # у невысокого куска 1-2 px сглаживания на нижней кромке стены
            # (цвет между стеной и землей) попадают в крышу или подпись —
            # это не сосед и не надпись
            if ((b8 > 0) & (b8 < WALL_ID)).sum() > (2 if is_mid else 0):
                continue
            if (below == WALL_ID).sum() * 10 > len(below):
                continue
            if is_mid and (np.asarray(ids[y0 + run:y0 + run + 8, gx])
                           == LABEL_ID).sum() > 2:
                continue
            ya = starts[starts <= yb]
            ya = int(ya[-1]) if len(ya) else 0
            if is_low or is_mid:
                if idc_roof is None:
                    idc_roof = np.asarray(ids[y:y + h, gx])
                # стена уступа внутри куска (терраса, залитая в крышу) —
                # над ней другой корпус: кусок берется только ниже нее
                inner = np.flatnonzero(idc_roof[ya:yb + 1] == WALL_ID)
                if len(inner):
                    ya = ya + int(inner[-1]) + 1
            if yb - ya < 4:
                continue
            kind[ya:yb + 1, j] = 1 if is_low else (3 if is_mid else 2)
            hs[ya:yb + 1, j] = min(run, 65535)
    if not kind.any():
        return None
    parts = []
    for kv, wmin in ((1, min_w), (3, max(min_w, lo_w)), (2, 3 * min_w)):
        low = (kind == kv).astype(np.uint8)
        if not low.any():
            continue
        # отдельные столбцы выпадают (значок на стене, излом кромки) —
        # разрывы до 5 шагов затягиваются, высота — по измеренным
        low = cv2.morphologyEx(low, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
        hk = cv2.dilate(np.where(kind == kv, hs, 0).astype(np.uint16),
                        np.ones((1, 7), np.uint8))
        low &= rs
        n, lbl, st, _ = cv2.connectedComponentsWithStats(low, 8)
        for i in range(1, n):
            cx, cy, cw, ch = (int(v) for v in st[i, :4])
            # невысокая часть — и в глубину не меньше lo_w: полоска в
            # полметра у края крыши (обводка, козырек) после переноса
            # повисала на углу основной части «шипом»
            if cw * step < wmin or ch < (max(4, lo_w) if kv == 3 else 4):
                continue
            sub = lbl[cy:cy + ch, cx:cx + cw] == i
            if kv == 3:
                # верх невысокой части — кромка крыши или стена уступа
                # (переход к корпусу), участками. Если срез стеной внутри
                # крыши (линия на крыше) то есть, то нет через каждые
                # несколько столбцов — это не отдельная часть, а шум:
                # фундамент получал «гребенку»
                top = np.argmax(sub, axis=0)
                cols = np.arange(cw)
                # срез — если крыша продолжается выше хотя бы на 8 px
                # (обводка у самой кромки крыши иногда — пиксели стены)
                yt = cy + top - 8
                above = (np.where(yt >= 0, rs[np.maximum(yt, 0), cx + cols],
                                  0) > 0).astype(np.int8)
                if int(np.abs(np.diff(above)).sum()) > max(4, cw // 40):
                    continue
            if kv >= 2:
                # высокая (и невысокая) часть — только по сплошь измеренной
                # стене: если высокими оказались редкие столбцы (вывеска,
                # пандус под стеной), закрытие разрывов рисовало «пилу» по
                # кромке
                meas = ((kind[cy:cy + ch, cx:cx + cw] == kv) & sub).any(0)
                if meas.sum() < 0.6 * cw:
                    continue
            ph = float(np.median(hk[cy:cy + ch, cx:cx + cw][sub]))
            # обратно на полную ширину: каждый выбранный столбец — step
            full = np.repeat(sub, step, axis=1).astype(np.uint8)
            parts.append((x + cx * step, y + cy, full, ph, kv))
    if not parts:
        return None
    return x, y, w, h, parts


def _split_footprint(polygon_pts, hole_pts, cnt, wall, shift, min_w,
                     min_diff, lo_diff=None, lo_w=0, no_high=False,
                     lo_frac=0.25):
    """
    Фундамент с разными сдвигами частей (см. _low_parts): кольца в
    пикселях маски или None, если здание опускается целиком.
    Растры — только в рамке здания (с запасом снизу на сдвиг).
    """
    lp = _low_parts(cnt, wall, shift, min_w, min_diff, lo_diff=lo_diff,
                    lo_w=lo_w, holes=hole_pts, no_high=no_high,
                    lo_frac=lo_frac)
    if lp is None:
        return None
    x, y, w, h, parts = lp
    pad = 4
    S = 16
    top = int(math.ceil(max([shift] + [p[3] for p in parts]))) + 2 * pad
    hh, ww = h + top, w + 2 * pad + 4
    off = np.array([x - pad, y - pad], np.float64)

    def draw(dst, rings, val):
        pts = [np.round((np.asarray(r, np.float64) - off) * S)
               .astype(np.int32) for r in rings]
        cv2.fillPoly(dst, pts, val, shift=4)

    main = np.zeros((hh, ww), np.uint8)
    draw(main, [polygon_pts], 1)
    if hole_pts:
        draw(main, hole_pts, 0)
    lows = []
    k5 = np.ones((5, 5), np.uint8)
    for px0, py0, part, ph, kv in parts:
        ph_, pw_ = part.shape
        ox, oy = px0 - x + pad, py0 - y + pad
        # часть с запасом 4 px — раздвижка полигона на edge_px
        a0, b0 = max(oy - 4, 0), max(ox - 4, 0)
        a1, b1 = min(oy + ph_ + 4, hh), min(ox + pw_ + 4, ww)
        m = np.zeros((a1 - a0, b1 - b0), np.uint8)
        pa, pb = oy - a0, ox - b0
        m[pa:pa + ph_, pb:pb + pw_] = part[:a1 - a0 - pa, :b1 - b0 - pb]
        m = cv2.dilate(m, k5)
        m &= main[a0:a1, b0:b1]
        if m.sum() < 0.5 * part.sum():
            continue
        if kv == 3 and lo_w:
            # столбцы у края невысокой части, не попавшие в нее (сглаженный
            # угол, наклонная сторона), остались бы в основной части и
            # ушли вниз на общий сдвиг узкой «ногой» — полоски основной
            # части уже lo_w рядом с невысокой частью отходят к ней
            K = int(lo_w) | 1
            c0, c1 = max(b0 - K, 0), min(b1 + K, ww)
            mw = np.zeros((a1 - a0, c1 - c0), np.uint8)
            mw[:, b0 - c0:b0 - c0 + m.shape[1]] = m
            # зубцы внутри части (столбцы, где кусок начался ниже: значок
            # на крыше) — тоже к ней, иначе по кромке выходила «гребенка»
            mw = cv2.morphologyEx(mw, cv2.MORPH_CLOSE, np.ones((1, K), np.uint8),
                                  borderType=cv2.BORDER_CONSTANT,
                                  borderValue=0) & main[a0:a1, c0:c1]
            rem = main[a0:a1, c0:c1] & (1 - mw)
            sl = rem & (1 - cv2.morphologyEx(rem, cv2.MORPH_OPEN,
                                             np.ones((1, K), np.uint8)))
            sl &= cv2.dilate(mw, np.ones((1, 2 * K + 1), np.uint8))
            m, b0 = mw | sl, c0
        lows.append((a0, b0, m, ph))
    if not lows:
        return None
    for a0, b0, m, ph in lows:
        if ph < shift:
            # низкая часть уходит из основной; высокая остается в ней
            # (опущена на общий сдвиг) и дотягивается вниз своей
            # копией — фундамент крыла от верха до своего основания
            sub = main[a0:a0 + m.shape[0], b0:b0 + m.shape[1]]
            sub[m > 0] = 0
    fp = np.zeros_like(main)
    d = int(round(shift))
    fp[d:] = main[:hh - d]
    del main
    for a0, b0, m, ph in lows:
        dd = int(round(ph))
        # высокая часть — сплошной «протяжкой» от общего сдвига до своего:
        # короткий по вертикали кусок иначе оторвался бы от основной части
        if ph < shift:
            y0 = a0 + dd
            y1 = min(y0 + m.shape[0], hh)
            if y1 > y0:
                fp[y0:y1, b0:b0 + m.shape[1]] |= m[:y1 - y0]
            continue
        # высокая часть — по столбцам от верха копии на общем сдвиге до
        # низа копии на своем: короткий по вертикали кусок иначе
        # оторвался бы от основной части, а дискретные копии дают пилу
        ext = np.zeros((m.shape[0] + dd - d, m.shape[1]), np.uint8)
        ext[:m.shape[0]] |= m
        ext[dd - d:] |= m
        ext = (np.maximum.accumulate(ext, axis=0)
               & np.maximum.accumulate(ext[::-1], axis=0)[::-1])
        y0 = a0 + d
        y1 = min(y0 + ext.shape[0], hh)
        if y1 > y0:
            fp[y0:y1, b0:b0 + m.shape[1]] |= ext[:y1 - y0]
    # швы между частями: округление сдвига (3 px) и вертикальные щели
    # у наклонной стороны корпуса — столбцы, где крыша корпуса и
    # пристройки идут одним куском, уходят вниз вместе с корпусом
    k = max(5, int(min_w) // 2) | 1
    # поле на ширину ядра: закрытие у края массива (эрозия считает
    # «за краем» заполненным) тянуло полосу до края — «нос» сбоку
    fp = cv2.copyMakeBorder(fp, 2, 2, k, k, cv2.BORDER_CONSTANT, value=0)
    cv2.morphologyEx(fp, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), dst=fp)
    cv2.morphologyEx(fp, cv2.MORPH_CLOSE, np.ones((1, k), np.uint8), dst=fp)
    # и наоборот, узкие вертикальные осколки корпуса у края пристройки
    # (столбцы, не попавшие в низкую часть), опущенные на высоту корпуса
    cv2.morphologyEx(fp, cv2.MORPH_OPEN, np.ones((1, k), np.uint8), dst=fp)
    cv2.morphologyEx(fp, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), dst=fp)
    cs, hr = cv2.findContours(fp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE,
                              offset=(-k, -2))
    del fp
    if hr is None:
        return None
    hr = hr[0]
    outer = [i for i, q in enumerate(hr) if q[3] == -1]
    if not outer:
        return None
    i0 = max(outer, key=lambda i: cv2.contourArea(cs[i]))
    if cv2.contourArea(cs[i0]) < 0.8 * sum(cv2.contourArea(cs[i])
                                           for i in outer):
        return None              # части разошлись — не рискуем
    rings = []
    for i in [i0] + [j for j, q in enumerate(hr) if q[3] == i0]:
        r = cv2.approxPolyDP(cs[i], 1.0, True)[:, 0].astype(np.float64)
        if len(r) < 3:
            continue
        r = r + 0.5
        r = grow_polygon(r, 0.5) if i == i0 else 2 * r - grow_polygon(r, 0.5)
        rings.append(r + off)
    if not rings or _ring_self_cross(rings[0]):
        return None
    return rings


def _segments_cross(a, b):
    """Есть ли пересечение или касание отрезков двух ломаных (кольца)."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    p, r = a, np.roll(a, -1, axis=0) - a
    q, s = b, np.roll(b, -1, axis=0) - b
    # все пары отрезков сразу
    rxs = r[:, None, 0] * s[None, :, 1] - r[:, None, 1] * s[None, :, 0]
    qp = q[None, :, :] - p[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[..., 0] * s[None, :, 1] - qp[..., 1] * s[None, :, 0]) / rxs
        u = (qp[..., 0] * r[:, None, 1] - qp[..., 1] * r[:, None, 0]) / rxs
    ok = (np.abs(rxs) > 1e-12) & (t >= -1e-9) & (t <= 1 + 1e-9) \
        & (u >= -1e-9) & (u <= 1 + 1e-9)
    return bool(ok.any())


def _rings_cross(a, b):
    return _segments_cross(a, b)


def _ring_self_cross(pts):
    """Кольцо пересекает само себя (несоседние стороны пересекаются)."""
    a = np.asarray(pts, np.float64)
    n = len(a)
    if n < 4:
        return False
    p, r = a, np.roll(a, -1, axis=0) - a
    rxs = r[:, None, 0] * r[None, :, 1] - r[:, None, 1] * r[None, :, 0]
    qp = p[None, :, :] - p[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[..., 0] * r[None, :, 1] - qp[..., 1] * r[None, :, 0]) / rxs
        u = (qp[..., 0] * r[:, None, 1] - qp[..., 1] * r[:, None, 0]) / rxs
    ok = (np.abs(rxs) > 1e-12) & (t >= -1e-9) & (t <= 1 + 1e-9) \
        & (u >= -1e-9) & (u <= 1 + 1e-9)
    i, j = np.indices((n, n))
    adjacent = (np.abs(i - j) <= 1) | (np.abs(i - j) == n - 1)
    # параллельные несоседние стороны, лежащие на одной прямой и
    # перекрывающиеся, тоже ошибка — но после упрощения их не бывает
    return bool((ok & ~adjacent).any())


def _drop_spikes(pts, min_len=1.0):
    """Убирает вершины коротких зигзагов (стороны короче min_len px):
    при раздвижке такие места выворачиваются и кольцо пересекает себя."""
    pts = [np.asarray(p, np.float64) for p in pts]
    changed = True
    while changed and len(pts) > 4:
        changed = False
        for k in range(len(pts)):
            if np.hypot(*(pts[(k + 1) % len(pts)] - pts[k])) < min_len:
                del pts[(k + 1) % len(pts)]
                changed = True
                break
    return np.array(pts)


def safe_grow(pts, d):
    """grow_polygon, но без самопересечений: при выворачивании сначала
    убираются мелкие зигзаги, а если и это не помогло — контур
    остается без раздвижки."""
    g = grow_polygon(pts, d)
    if not _ring_self_cross(g):
        return g
    for min_len in (1.5, 3.0):
        p2 = _drop_spikes(pts, min_len)
        g = grow_polygon(p2, d)
        if len(p2) >= 3 and not _ring_self_cross(g):
            return g
    return np.asarray(pts, np.float64)


def _ring_inside(inner, outer, margin=0.25):
    """Кольцо inner целиком внутри outer и не касается его."""
    o = np.asarray(outer, np.float32).reshape(-1, 1, 2)
    for x, y in np.asarray(inner, np.float64):
        if cv2.pointPolygonTest(o, (float(x), float(y)), True) <= margin:
            return False
    return not _segments_cross(inner, outer)


def _wall_hits(wall, xs, ys):
    """Есть ли стена в точках (xs, ys) маски стен (IdMask или 0/255)."""
    H, W = wall.shape[:2]
    ok = (xs >= 0) & (ys >= 0) & (xs < W) & (ys < H)
    out = np.zeros(len(xs), bool)
    if ok.any():
        if isinstance(wall, IdMask):
            out[ok] = wall.src[ys[ok], xs[ok]] == wall.value
        else:
            out[ok] = wall[ys[ok], xs[ok]] > 0
    return out


def _edge_wall_share(poly, p, q, wall, offs=(2, 4, 6, 8)):
    """Доля точек ребра p-q, у которых снаружи полигона (2-8 px по
    нормали) видна стена."""
    d = q - p
    ln = float(np.hypot(*d))
    if ln < 1:
        return 0.0
    nrm = np.array([d[1], -d[0]]) / ln
    mid = (p + q) / 2
    if cv2.pointPolygonTest(poly, (float(mid[0] + 3 * nrm[0]),
                                   float(mid[1] + 3 * nrm[1])), False) > 0:
        nrm = -nrm               # нормаль смотрела внутрь
    m = max(int(ln / 3), 2)
    t = np.linspace(0.05, 0.95, m)
    pts = p[None, :] + t[:, None] * d[None, :]
    hit = np.zeros(m, bool)
    for o in offs:
        qq = np.round(pts + o * nrm).astype(np.int64)
        hit |= _wall_hits(wall, qq[:, 0], qq[:, 1])
    return float(hit.mean())


def _fill_v_notches(pts, ids, ground, max_side, max_deg=60.0,
                    wide_deg=90.0, wide_side=None):
    """
    Узкие V-образные вырезы в крае крыши: подпись подъезда поперек
    кромки крыши и стены (часть текста над стеной остается вне крыши) и
    конец дорожки у края крыши (с одной стороны уже стена, и проем не
    сшит). Контур уходит клином внутрь крыши на 1-1.5 м.

    Вогнутая вершина с углом выреза меньше max_deg и сторонами не
    длиннее max_side убирается (вырез заливается по хорде), если в
    треугольнике выреза нет земли (GROUND_FLAG — не больше 10%) и стены
    меньше половины: настоящие выемки зданий
    прямоугольные, а клин между корпусами — с землей или стеной.
    Почти земля (LINE_FLAG: ореол подписи, белая линия) допускается до
    25%.
    Вырез тупее (max_deg..wide_deg) — подпись номера дома на стыке стены
    соседа и крыши — убирается с той же проверкой, если обе стороны не
    длиннее wide_side (половина max_side): у настоящих углов и эркеров
    стороны длиннее, а углы прямые.
    pts — вершины в пикселях маски; возвращает новый массив.
    """
    pts = np.asarray(pts, np.float64)
    if ids is None or len(pts) < 5:
        return pts
    H, W = ids.shape
    s = np.sign(_signed_area(pts))
    cos_max = math.cos(math.radians(max_deg))
    if wide_side is None:
        wide_side = max_side / 2.0
    cos_wide = math.cos(math.radians(wide_deg))
    changed = True
    while changed and len(pts) >= 5:
        changed = False
        n = len(pts)
        for i in range(n):
            p, v, q = pts[i - 1], pts[i], pts[(i + 1) % n]
            a, b = p - v, q - v
            la, lb = math.hypot(*a), math.hypot(*b)
            if la < 1 or lb < 1 or la > max_side or lb > max_side:
                continue
            cr = (v - p)[0] * (q - v)[1] - (v - p)[1] * (q - v)[0]
            if s * cr >= 0:
                continue                  # выпуклая вершина
            cos_v = np.dot(a, b) / (la * lb)
            if cos_v < cos_max and (cos_v <= cos_wide + 1e-6 or
                                    la > wide_side or lb > wide_side):
                continue                  # вырез не острый или глубокий
            x0, y0 = np.floor(np.min([p, v, q], axis=0)).astype(int)
            x1, y1 = np.ceil(np.max([p, v, q], axis=0)).astype(int) + 1
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            tri = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(tri, [np.round((np.array([p, v, q]) - [x0, y0])
                                        * 16).astype(np.int32)], 1, shift=4)
            sel = tri > 0
            k = int(sel.sum())
            if k < 4:
                continue
            v_ids = np.asarray(ids[y0:y1, x0:x1])[sel]
            if (v_ids == WALL_ID).sum() * 2 > k:
                continue
            if ground is not None:
                # точный цвет земли — не больше 10%, вместе с почти
                # землей (светлый ореол подписи, белая линия) — 25%
                g = np.asarray(ground[y0:y1, x0:x1])[sel]
                ng = int((g == GROUND_FLAG).sum())
                if ng * 10 > k or (ng + int((g == LINE_FLAG).sum())) * 4 > k:
                    continue
            cand = np.delete(pts, i, axis=0)
            if _ring_self_cross(cand):
                continue
            pts = cand
            changed = True
            break
    return pts


def _cut_wall_spikes(pts, wall, max_deg=35.0, max_share=0.25, min_wall=0.6):
    """
    Срезает острые клинья-иглы крыши, зажатые между стенами.

    Грань фасада у внутреннего угла высокого корпуса бывает освещена так,
    что ее цвет совпадает с цветом крыши: в маске от крыши вниз уходит
    узкий клин между двумя полосами стены (боковой и фасадной), и контур
    рисует иглу с углом ~30°, которую повторяет и фундамент.

    Клин срезается, если: угол вершины меньше max_deg, соседняя вершина
    вогнутая (клин торчит из тела здания, а не угол треугольного дома),
    снаружи обеих сторон клина не меньше чем на min_wall их длины видна
    стена (у настоящих острых углов — земля или соседние крыши), а
    срезанное — не больше max_share площади. Срез идет от вогнутой
    вершины по главному направлению здания до другой стороны клина:
    стороны зданий взаимно перпендикулярны.
    """
    pts = np.asarray(pts, np.float64)
    if wall is None or len(pts) < 5:
        return pts
    cos_max = math.cos(math.radians(max_deg))
    for _ in range(4):           # игл у здания немного; без зацикливания
        n = len(pts)
        sa = _signed_area(pts)
        total = abs(sa)
        if total <= 0 or n < 5:
            break
        sgn = 1.0 if sa > 0 else -1.0
        poly = pts.astype(np.float32).reshape(-1, 1, 2)
        ang = _dominant_angle(pts)
        if ang is None:
            break
        axes = [np.array([math.cos(ang), math.sin(ang)]),
                np.array([-math.sin(ang), math.cos(ang)])]

        def turn(i):
            a = pts[i % n] - pts[(i - 1) % n]
            b = pts[(i + 1) % n] - pts[i % n]
            return sgn * (a[0] * b[1] - a[1] * b[0])

        done = False
        for k in range(n):
            T = pts[k]
            ia, ib = (k - 1) % n, (k + 1) % n
            A, B = pts[ia], pts[ib]
            va, vb = A - T, B - T
            la, lb = float(np.hypot(*va)), float(np.hypot(*vb))
            if la < 1 or lb < 1 or turn(k) <= 0:
                continue
            if float(np.dot(va, vb)) / (la * lb) < cos_max:
                continue
            for ir, other in ((ib, A), (ia, B)):
                if turn(ir) >= 0:
                    continue         # сосед не вогнутый
                R = pts[ir]
                best = None
                e = other - T
                for u in axes:
                    # пересечение прямой R + t·u с отрезком T + s·e
                    den = u[0] * e[1] - u[1] * e[0]
                    if abs(den) < 1e-9:
                        continue
                    w = T - R
                    t = (w[0] * e[1] - w[1] * e[0]) / den
                    sp = (w[0] * u[1] - w[1] * u[0]) / den
                    if 0.02 < sp < 0.98 and (best is None
                                             or abs(t) < abs(best[0])):
                        best = (t, T + sp * e)
                if best is None:
                    continue
                Q = best[1]
                cut = abs(_signed_area(np.array([T, R, Q])))
                if cut > max_share * total:
                    continue
                if (_edge_wall_share(poly, T, Q, wall) < min_wall
                        or _edge_wall_share(poly, T, R, wall) < min_wall):
                    continue
                new = pts.copy()
                new[k] = Q
                if _ring_self_cross(new):
                    continue
                pts = new
                done = True
                break
            if done:
                break
        if not done:
            break
    return pts


def _drop_thin_parts(roi, d):
    """
    Убирает из здания тонкие длинные отростки тоньше d пикселей —
    заборы и ограды, примыкающие к зданию (Яндекс рисует их узкой
    «стенкой» того же серого цвета). Открытие кругом диаметра d
    срезает все тоньше d; из срезанного удаляются только вытянутые куски
    (заборы), а короткие (скругленные открытием углы) возвращаются.
    """
    if d < 3 or not roi.any():
        return roi
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    opened = cv2.morphologyEx(roi, cv2.MORPH_OPEN, kern)
    thin = cv2.bitwise_and(roi, cv2.bitwise_not(opened))
    del opened
    cs, _ = cv2.findContours(thin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        (_, _), (a, b), _ = cv2.minAreaRect(c)
        length, area = max(a, b), cv2.contourArea(c)
        if length >= 2.0 * d and area <= 0.6 * length * d:
            x, y, w, h = cv2.boundingRect(c)
            piece = np.zeros((h, w), np.uint8)
            cv2.drawContours(piece, [c - np.array([[x, y]])], -1, 255, -1)
            piece &= thin[y:y + h, x:x + w]
            roi[y:y + h, x:x + w][piece > 0] = 0
    return roi


def _smooth_component(cnt, holes, k, thin_px=0):
    """
    Одно здание (внешний контур и дыры) растеризуется отдельно, и в нем
    закрытием заливаются щели, а открытием срезаются шипы шириной до k
    пикселей. Соседние здания при этом не склеиваются — каждое
    обрабатывается в своей рамке. Возвращает список (контур, [дыры]):
    открытие может разделить здание по узкой перемычке.
    """
    x, y, w, h = cv2.boundingRect(cnt)
    pad = max(k, int(thin_px)) + 2
    off = np.array([[x - pad, y - pad]])
    roi = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    cv2.drawContours(roi, [cnt - off], -1, 255, -1)
    if holes:
        cv2.drawContours(roi, [c - off for c in holes], -1, 0, -1)
        # контур дыры проходит по пикселям здания вокруг нее — вернуть
        cv2.drawContours(roi, [c - off for c in holes], -1, 255, 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cv2.morphologyEx(roi, cv2.MORPH_CLOSE, kern, dst=roi)
    cv2.morphologyEx(roi, cv2.MORPH_OPEN, kern, dst=roi)
    if thin_px:
        _drop_thin_parts(roi, int(thin_px))
        # после удаления забора на месте стыка остается ступенька
        cv2.morphologyEx(roi, cv2.MORPH_OPEN, kern, dst=roi)
    cs, hr = cv2.findContours(roi, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hr is None:
        return []
    hr = hr[0]
    out = []
    for i, hh in enumerate(hr):
        if hh[3] != -1:
            continue
        hs = []
        j = hh[2]
        while j != -1:
            hs.append(cs[j] + off)
            j = hr[j][0]
        out.append((cs[i] + off, hs))
    return out


def _occluded_notch(box, cnt, mask, wall, tol, min_roof=0.9,
                    max_wall=0.03):
    """
    True, если все, чем прямоугольник box шире контура cnt (без полос
    шириной tol у сторон), — крыша другого здания: выемку закрыла
    поднятая крыша более высокого соседа, а своя крыша под ней
    продолжается. Между крышами при этом нет стены: если бы выемка
    была настоящей (низкая пристройка во внутреннем углу дома), под
    краем крыши дома в выемке была бы видна его стена.
    wall — IdMask (нужна маска номеров), mask — маска категории.
    """
    if not isinstance(wall, IdMask):
        return False
    ids = wall.src
    H, W = ids.shape
    q = np.round(np.asarray(box, np.float64)).astype(np.int32)
    x0, y0 = np.maximum(q.min(0), 0)
    x1, y1 = np.minimum(q.max(0) + 1, [W, H])
    if x1 - x0 < 3 or y1 - y0 < 3:
        return False
    rb = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(rb, [q - [x0, y0]], 1)
    cv2.drawContours(rb, [cnt - np.array([[x0, y0]])], -1, 0, -1)
    k = int(2 * tol) + 1
    cv2.morphologyEx(rb, cv2.MORPH_OPEN, np.ones((k, k), np.uint8), dst=rb)
    sel = rb > 0
    n = int(sel.sum())
    if not n:
        return False
    v = ids[y0:y1, x0:x1][sel]
    own = mask[y0:y1, x0:x1][sel] > 0
    roof = (v > 0) & (v < WALL_ID) & ~own
    n_wall = int(np.count_nonzero(v == WALL_ID))
    return roof.sum() >= min_roof * n and n_wall <= max_wall * n


def contours_to_features(mask, tx_min, ty_min, zoom, min_area=100,
                         rect_threshold=0.82, simplify=0.015,
                         min_width=8, offset=(0.0, 0.0), eps_cap=8.0,
                         edge_px=1.5, cancel_cb=None, wall=None,
                         footprints=None, smooth_px=0, ground=None,
                         notch_px=0):
    """
    Финальные контуры -> список GeoJSON-фич в EPSG:3395.

    smooth_px — сглаживание мелких огрехов: у каждого здания отдельно
    (соседи не склеиваются) заливаются щели и срезаются шипы уже этого
    размера в пикселях — следы дорожек под крышей, края подписей.

    rect_threshold — если площадь контура покрывает такую долю его
    минимального повернутого прямоугольника, контур заменяется этим
    прямоугольником. Иначе пробуем ортогонализацию (спрямление до
    прямых углов для Г/Т/П-образных зданий). 0 отключает и то, и другое.
    simplify — доля периметра для упрощения контуров-исключений.
    min_width — минимальная ширина объекта в пикселях: тонкие вытянутые
    объекты (заборы, обводки дорог) отбрасываются.
    offset — сдвиг результата в пикселях (x вправо, y вниз): компенсация
    псевдо-3D Яндекса, который смещает крышу здания влево-вверх.
    eps_cap — потолок допуска упрощения в пикселях. Без него допуск
    растет пропорционально периметру, и у больших агломераций
    упрощение срезает целые выступы диагоналями.
    ground, notch_px — маска флагов земли и предел стороны V-образного
    выреза, который заливается (см. _fill_v_notches); 0 — не заливать.
    """
    # все точки контура (без сжатия) — нужны для проверки сторон
    # RETR_CCOMP: внешние контуры и их дыры (дворы, световые колодцы)
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP,
                                      cv2.CHAIN_APPROX_NONE)
    hier = hier[0] if hier is not None else []
    holes_of = {}
    for i, h in enumerate(hier):
        if h[3] != -1:
            holes_of.setdefault(int(h[3]), []).append(i)
    items = []          # (внешний контур, [дыры]) в координатах маски
    for i, h in enumerate(hier):
        if h[3] != -1:
            continue
        cnt = contours[i]
        holes = [contours[j] for j in holes_of.get(i, [])]
        if smooth_px >= 2 and cv2.contourArea(cnt) > min_area:
            items.extend(_smooth_component(cnt, holes, int(smooth_px),
                                           thin_px=int(min_width)))
        else:
            items.append((cnt, holes))
    del contours, holes_of
    features = []
    fid = 0
    off_x, off_y = offset
    # допуск подгонки прямых углов: ~0.4 м (половина eps_cap ~0.8 м),
    # но не меньше 2 пикселей — шум растра на краю
    fit_tol = max(2.0, 0.5 * eps_cap)
    for n_done, (cnt, holes) in enumerate(items):
        _tick(cancel_cb, n_done, 32)
        area = cv2.contourArea(cnt)
        if area <= min_area:
            continue

        rect = cv2.minAreaRect(cnt)
        rect_w, rect_h = rect[1]
        rect_area = rect_w * rect_h

        if min_width > 0:
            # Толщина как диаметр максимальной вписанной окружности:
            # у изогнутого забора минимальный повернутый прямоугольник
            # широкий (короткая сторона равна плечу изгиба), а вписанная
            # окружность честно меряет толщину ленты любой формы.
            bx, by, bw, bh = cv2.boundingRect(cnt)
            # рамка в 1 px, чтобы у distanceTransform всегда был ноль
            roi = np.zeros((bh + 2, bw + 2), dtype=np.uint8)
            cv2.drawContours(roi, [cnt - np.array([[bx - 1, by - 1]])],
                             -1, 255, -1)
            thickness = 2.0 * float(
                cv2.distanceTransform(roi, cv2.DIST_L2, 3).max())
            if thickness < min_width:
                continue  # забор, обводка, прочие тонкие объекты

        polygon_pts = None
        if rect_threshold > 0 and rect_area > 0:
            # Сначала всегда ортогонализация: она сохраняет ступеньки
            # и выемки с прямыми углами, а чистый прямоугольник сама
            # сводит к 4 вершинам. Дома с небольшими выступами больше
            # не выпрямляются в сплошной прямоугольник.
            arc = cv2.arcLength(cnt, True)
            eps_fine = min(0.006 * arc, eps_cap * 0.6)
            fine = cv2.approxPolyDP(cnt, eps_fine, True)[:, 0]
            polygon_pts = _orthogonalize(fine)
            # спрямление принимается, только если нигде не отходит от
            # настоящего контура дальше допуска (~0.4 м). Иначе у зданий
            # с непрямыми углами (86° и т.п.) одна сторона разворачивалась,
            # и из-под полигона выглядывала крыша
            if (polygon_pts is not None
                    and not _edges_follow_contour(polygon_pts, cnt, fit_tol)):
                polygon_pts = None
            # запасной вариант: ортогонализация не вышла, но форма
            # по заполнению почти прямоугольная — ровный прямоугольник
            # по доминирующему направлению ребер
            if polygon_pts is None and area / rect_area >= rect_threshold:
                box = _oriented_box(cnt)
                # прямоугольник принимается, только если не отходит от
                # контура: у зданий, обрезанных краем области, и у зданий
                # с непрямыми углами «почти прямоугольник» неточен.
                # Проверка сторон смотрит только на точки контура в полосе
                # у каждой стороны и не видит срезанных углов и уступов,
                # ушедших от стороны дальше полосы (у ступенчатой высотки
                # углы прямоугольника захватывали фон на 3 м), поэтому
                # нужен еще и общий отход не больше eps_cap
                # Исключение — выемка, которую закрывает поднятая крыша
                # более высокого соседа (магазин под торцом высотки):
                # крыша низкого здания под ней продолжается, и без
                # прямоугольника в фундаменте оставался вырез
                if (_edges_follow_contour(box, cnt, fit_tol)
                        and (_max_deviation(box, cnt) <= eps_cap
                             or _occluded_notch(box, cnt, mask, wall,
                                                fit_tol))):
                    polygon_pts = box
        if polygon_pts is None:
            # Не прямоугольная по характеру форма — упрощенный контур
            arc = cv2.arcLength(cnt, True)
            epsilon = min(simplify * arc, eps_cap)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            polygon_pts = approx[:, 0]
            boxed = False
            if (rect_threshold > 0 and len(approx) == 4
                    and cv2.isContourConvex(approx)):
                box = _oriented_box(cnt)
                if (_edges_follow_contour(box, cnt, fit_tol)
                        and _max_deviation(box, cnt) <= eps_cap):
                    polygon_pts = box
                    boxed = True
            if rect_threshold > 0 and not boxed:
                # Упрощение с допуском eps_cap (~0.8 м) на уступах
                # глубиной 1–2 м рисовало трапеции вместо прямоугольных
                # выступов и срезало углы диагоналями. Поэтому контур
                # упрощается мельче (~0.3 м), а почти осевые ребра
                # спрямляются к главному направлению; настоящие косые
                # ребра (эркеры, скошенные торцы) остаются. Отход от
                # контура — не больше eps_cap, как у прежнего упрощения
                eps_f = min(simplify * arc, 0.35 * eps_cap)
                fine = cv2.approxPolyDP(cnt, eps_f, True)[:, 0]
                snapped = _snap_to_axes(fine, chamfer=3.0 * eps_f,
                                        short_len=2.5 * eps_cap,
                                        max_move=0.7 * fit_tol,
                                        jog=0.75 * eps_cap)
                cand = None
                if (snapped is not None and len(snapped) >= 3
                        and not _ring_self_cross(snapped)
                        and _max_deviation(snapped, cnt) <= eps_cap):
                    cand = snapped
                elif len(fine) >= 3:
                    cand = fine
                # мелкое упрощение не должно добавлять острых шипов: на
                # тонком отростке (переход к соседнему корпусу) оно рисует
                # иглу, которую грубое упрощение притупляло
                if cand is not None and (_n_acute(cand)
                                         <= _n_acute(polygon_pts)):
                    polygon_pts = cand

        if len(polygon_pts) < 3:
            continue
        if wall is not None:
            # иглы между стенами (освещенная грань фасада цвета крыши)
            polygon_pts = _cut_wall_spikes(polygon_pts, wall)
            if notch_px > 0 and isinstance(wall, IdMask):
                polygon_pts = _fill_v_notches(polygon_pts, wall.src, ground,
                                              notch_px)

        # OpenCV проводит контур через центры крайних пикселей: +0.5
        # переводит индексы пикселей в координаты их центров, а раздвижка
        # на edge_px возвращает внешний край пикселей (0.5) и обводку
        # крыши, цвет которой не попадает в диапазон категории
        polygon_pts = safe_grow(np.asarray(polygon_pts, np.float64) + 0.5,
                                edge_px)
        if _ring_self_cross(polygon_pts):
            # спрямление или упрощение сложной формы вывернуло контур
            # (узкие проходы между корпусами) — берем простое упрощение
            # исходного контура, а в крайнем случае — сам контур
            polygon_pts = None
            for eps in (eps_cap * 0.5, 1.0):
                p = cv2.approxPolyDP(cnt, eps, True)[:, 0]
                if len(p) < 3:
                    continue
                p = safe_grow(np.asarray(p, np.float64) + 0.5, edge_px)
                if not _ring_self_cross(p):
                    polygon_pts = p
                    break
            if polygon_pts is None:
                polygon_pts = np.asarray(
                    cv2.approxPolyDP(cnt, 0.5, True)[:, 0], np.float64) + 0.5

        # дворы: упрощенный контур дыры, ужатый на edge_px (обводка
        # крыши по краю двора принадлежит зданию)
        hole_pts = []
        for hc in holes:
            if cv2.contourArea(hc) <= min_area:
                continue
            eps = min(simplify * cv2.arcLength(hc, True), eps_cap)
            hp = cv2.approxPolyDP(hc, eps, True)[:, 0].astype(np.float64) + 0.5
            if len(hp) < 3:
                continue
            grown = grow_polygon(hp, edge_px)
            hp = 2 * hp - grown                   # сдвиг внутрь двора
            # двор упрощается отдельно от внешнего контура: если стена
            # между двором и улицей тонкая, кольца могли бы пересечься —
            # такой двор не записываем (геометрия была бы невалидной)
            if _ring_inside(hp, polygon_pts) and not any(
                    _rings_cross(hp, o) for o in hole_pts):
                hole_pts.append(hp)

        def rings(dy=0.0):
            out = []
            for pts in [polygon_pts] + hole_pts:
                r = [pixel_to_merc(p[0] + off_x, p[1] + dy + off_y,
                                   tx_min, ty_min, zoom) for p in pts]
                r.append(list(r[0]))   # замыкаем кольцо
                out.append(r)
            return out

        coords = rings()
        ring = coords[0]

        fid += 1
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": coords},
            "properties": {"id": fid, "area_px": float(area)},
        })

        # Фундамент: та же крыша, опущенная на высоту стены под ней
        if footprints is not None:
            # мелким зданиям (сарай, полоса гаражей за низким соседом)
            # хватает и частично видимой стены не ниже 0.8 м
            mpp0 = shift_to_ground_m(100.0, ring, zoom) / 100.0
            small = mpp0 > 0 and area * mpp0 * mpp0 < 300.0
            shift, occ, at_edge = wall_height_below(
                cnt, wall, details="edge",
                partial_px=(0.8 / mpp0 if small else 0))
            # здание обрезано нижним краем области: стена под ним осталась
            # за краем, измерению не верим — сдвиг найдется по зуму 16
            bx, by, bw, bh = cv2.boundingRect(cnt)
            mh, mw = mask.shape[:2]
            cut_bottom = by + bh >= mh - 1
            edge = bx <= 0 or by <= 0 or bx + bw >= mw - 1 or cut_bottom
            # сглаживание отодвигает контур от края области на несколько
            # пикселей: здание, обрезанное краем, не всегда edge. Для
            # исправлений по зуму 16 нужна уверенность, что здание целое
            em = max(2, int(smooth_px))
            cut = (edge or bx <= em or by <= em or bx + bw >= mw - 1 - em
                   or by + bh >= mh - 1 - em)
            cut_low = cut_bottom or by + bh >= mh - 1 - em
            if cut_bottom:
                shift = 0.0
            occluded = shift > 0 and occ >= 0.5
            if shift > 0:
                src = "wall_min" if occluded else "wall"
            else:
                src = "none"
            fp_coords = None
            split = None
            if src in ("wall", "wall_min"):
                # низкие пристройки под общей крышей — на свою высоту.
                # У wall_min (стена корпуса закрыта стилобатом или
                # соседом) тоже: крыло комплекса со своей стеной до земли
                # иначе опускалось на сдвиг корпуса и уходило на газон.
                # Высокие части при wall_min не ищутся (no_high), а порог
                # «ниже общего» мягче (15% вместо 25%): общий сдвиг тут —
                # нижняя граница, настоящая разница высот еще больше
                # (крыло 13.5 м при видимых 18 м корпуса — ровно 25%)
                mpp = shift_to_ground_m(100.0, ring, zoom) / 100.0
                split = (_split_footprint(polygon_pts, hole_pts, cnt, wall,
                                          shift, max(int(min_width), 4),
                                          3.0 / mpp, lo_diff=1.0 / mpp,
                                          lo_w=1.0 / mpp,
                                          no_high=src == "wall_min",
                                          lo_frac=(0.15 if src == "wall_min"
                                                   else 0.25))
                         if mpp > 0 else None)
                if split is not None:
                    fp_coords = []
                    for pts in split:
                        r = [pixel_to_merc(p[0] + off_x, p[1] + off_y,
                                           tx_min, ty_min, zoom) for p in pts]
                        r.append(list(r[0]))
                        fp_coords.append(r)
            footprints.append({
                "type": "Feature",
                "geometry": {"type": "Polygon",
                             "coordinates": fp_coords or rings(shift)},
                "properties": {"id": fid, "shift_px": shift,
                               "shift_m": shift_to_ground_m(shift, ring, zoom),
                               "shift_src": src,
                               "edge": bool(edge),
                               # внешнее кольцо крыши — для сверки с зумом
                               # 16 (фундамент из частей с разным сдвигом
                               # уже не копия крыши); task.py его убирает
                               "_roof": ring, "_cut": bool(cut),
                               # крыша касается нижнего края области:
                               # стена и, возможно, часть крыши за краем
                               "_cut_low": bool(cut_low),
                               # доля столбцов стены, срезанных нижним
                               # краем (см. measure_edge_walls)
                               "_wall_edge": (round(at_edge, 3)
                                              if shift > 0 else 0.0),
                               # части с разными сдвигами: сдвигать весь
                               # фундамент по зуму 16 нельзя
                               "_split": split is not None},
            })
    return features


def build_geojson(features):
    return {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::3395"}},
        "features": features,
    }


def process_mask(mask, tx_min, ty_min, zoom, min_area=100,
                 label_radius=10, rect_threshold=0.82, simplify=0.015,
                 min_width=8, offset=(0.0, 0.0), allowed=None, eps_cap=8.0,
                 wall=None, slit_px=0.0, edge_px=1.5, cancel_cb=None,
                 progress_cb=None, footprints=False, smooth_px=0,
                 ground=None):
    """Полный конвейер: чистка -> лечение вырезов -> дыры -> GeoJSON dict.

    allowed — маска подписей (для заращивания и лечения);
    wall — маска стен, нейтральная при лечении через оболочку;
    slit_px — ширина узких щелей, которые заполняются всегда.
    ground — маска с флагом земли (MaskBuilder.ground_view) для
    сшивки дорожек по крыше стилобата.
    Маска mask меняется на месте (ради памяти: на большой области каждая
    лишняя копия — это 1 байт на пиксель).
    """
    def stage(frac):
        _tick(cancel_cb)
        if progress_cb is not None:
            progress_cb(frac)

    m = mask
    if not m.any():
        return build_geojson([])  # категории нет в области — нечего делать
    stage(0.0)
    if allowed is not None:
        # ряды подписей, зажатые между кусками крыши, вливаются в здание
        m = absorb_labels(m, allowed, cancel_cb=cancel_cb, inplace=True)
    stage(0.15)
    m = clean_mask(m, label_radius, allowed, inplace=True)
    if isinstance(allowed, IdMask) and slit_px > 0:
        # дорожки по плоской крыше стилобата (см. bridge_gaps)
        m = bridge_gaps(m, allowed.src, slit_px, min_width,
                        ground=ground)
    stage(0.35)
    if allowed is not None:
        m = heal_label_bites(m, allowed, wall, slit_px=slit_px,
                             cancel_cb=cancel_cb, inplace=True)
    stage(0.65)
    m = fill_small_holes(m, min_area, inplace=True, label=allowed,
                         thin_px=min_width)
    stage(0.75)
    fps = [] if footprints else None
    feats = contours_to_features(m, tx_min, ty_min, zoom, min_area,
                                 rect_threshold, simplify, min_width, offset,
                                 eps_cap, edge_px, cancel_cb=cancel_cb,
                                 wall=wall, footprints=fps,
                                 smooth_px=smooth_px, ground=ground,
                                 notch_px=2.0 * slit_px)
    stage(1.0)
    gj = build_geojson(feats)
    if fps is not None:
        gj["footprints"] = fps   # фундаменты — отдельным списком
    return gj


# ----------------------------------------------------------------------
# Проверка сдвига по мелкому масштабу (зум 16)
# ----------------------------------------------------------------------
# На зумах 17 и крупнее Яндекс рисует здания в псевдообъеме: крыша поднята
# на высоту здания, под ней видна стена. На зуме 16 здания плоские —
# закрашен сам фундамент. Поэтому для зданий, у которых стену под крышей
# не видно (ее закрывает соседний корпус, подпись или край области),
# сдвиг можно найти иначе: опускать крышу вниз и искать положение,
# в котором она лучше всего совпадает с плоским зданием на зуме 16.
# Пиксель зума 16 крупный (около 1,3 м на широте 57°), поэтому совпадение
# считается на сетке в SUB раз мельче со сглаженной маской — так точность
# получается около 0,5 м.

FLAT_ZOOM = 16
# фон и газоны — не цвета зданий
_FLAT_SKIP = {REF_BACKGROUND, (255, 255, 255)} | set(BLEED_GROUNDS)


class FlatReference:
    """Склейка тайлов зума 16 и поиск сдвига крыши до фундамента."""

    SUB = 4

    def __init__(self, tx_min, tx_max, ty_min, ty_max, zoom=FLAT_ZOOM):
        self.tx_min, self.ty_min, self.zoom = tx_min, ty_min, zoom
        nx, ny = tx_max - tx_min + 1, ty_max - ty_min + 1
        # 0 — нет данных (такого цвета на карте Яндекса не бывает)
        self.img = np.zeros((ny * TILE_SIZE, nx * TILE_SIZE, 3), np.uint8)
        self._masks = {}

    def add_tile(self, tx, ty, data):
        if not data:
            return False
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != (TILE_SIZE, TILE_SIZE):
            return False
        x0 = (tx - self.tx_min) * TILE_SIZE
        y0 = (ty - self.ty_min) * TILE_SIZE
        self.img[y0:y0 + TILE_SIZE, x0:x0 + TILE_SIZE] = img[:, :, ::-1]
        self._masks.clear()
        return True

    def _px(self, ring):
        """Кольцо EPSG:3395 -> пиксели склейки зума 16 (float)."""
        r = np.asarray(ring, np.float64)
        k = TILE_SIZE * 2 ** self.zoom / (2 * ORIGIN_SHIFT)
        x = (r[:, 0] + ORIGIN_SHIFT) * k - self.tx_min * TILE_SIZE
        y = (ORIGIN_SHIFT - r[:, 1]) * k - self.ty_min * TILE_SIZE
        return np.stack([x, y], axis=1)

    def palette(self, rings, max_colors=4, min_share=0.08, near=None):
        """Цвета плоских зданий категории: самые частые цвета зума 16
        внутри уже найденных фундаментов (без краевых пикселей).
        Возвращает список диапазонов ((r,g,b) от, (r,g,b) до).

        near — диапазоны цвета крыш категории на крупном зуме: плоский
        цвет на зуме 16 почти тот же, поэтому цвета дальше 8 единиц от
        них (фон, газон, соседнее здание) отбрасываются. Если по
        фундаментам ничего не нашлось — берутся сами эти диапазоны."""
        def close(col):
            if not near:
                return tuple(col) not in _FLAT_SKIP
            return any(all(lo[i] - 8 <= col[i] <= hi[i] + 8 for i in range(3))
                       for lo, hi in near)

        fallback = [(tuple(max(0, v - 4) for v in lo),
                     tuple(min(255, v + 4) for v in hi))
                    for lo, hi in (near or [])]
        H, W = self.img.shape[:2]
        codes = []
        for ring in rings:
            p = self._px(ring[:-1])
            x0, y0 = np.floor(p.min(0)).astype(int) - 1
            x1, y1 = np.ceil(p.max(0)).astype(int) + 2
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(m, [np.round(p - [x0, y0]).astype(np.int32)], 1)
            m = cv2.erode(m, np.ones((3, 3), np.uint8))
            px = self.img[y0:y1, x0:x1][m > 0].astype(np.int32)
            if len(px):
                codes.append((px[:, 0] << 16) | (px[:, 1] << 8) | px[:, 2])
        if not codes:
            return fallback
        vals, cnts = np.unique(np.concatenate(codes), return_counts=True)
        vals, cnts = vals[cnts.argsort()[::-1]], np.sort(cnts)[::-1]
        out = []
        for v, c in zip(vals, cnts):
            if c < min_share * cnts.sum() or len(out) >= max_colors:
                break
            col = (int(v >> 16), int((v >> 8) & 255), int(v & 255))
            if v == 0 or not close(col):
                continue  # нет данных, фон или чужой цвет
            out.append((tuple(x - 3 for x in col), tuple(x + 3 for x in col)))
        return out or fallback

    def _mask(self, palette):
        key = tuple(palette)
        m = self._masks.get(key)
        if m is None:
            m = np.zeros(self.img.shape[:2], np.uint8)
            for lo, hi in palette:
                m |= cv2.inRange(self.img, np.array(lo, np.int32),
                                 np.array(hi, np.int32))
            m = m > 0
            self._masks[key] = m
        return m

    def match(self, roof_ring, palette, max_dy):
        """
        Опускает крышу (кольцо EPSG:3395) вниз на 0..max_dy пикселей
        зума 16 и для каждого положения считает совпадение (IoU) с плоскими
        зданиями нужного цвета. Возвращает массив IoU с шагом 1/SUB пикселя
        зума 16 или None, если здание вне склейки.
        """
        if not palette:
            return None
        S = self.SUB
        m = self._mask(palette)
        H, W = m.shape
        q = self._px(roof_ring[:-1]) * S
        pad = 3 * S
        gx0 = int(math.floor((q[:, 0].min() - pad) / S))
        gy0 = int(math.floor((q[:, 1].min() - pad) / S))
        gx1 = int(math.ceil((q[:, 0].max() + pad) / S))
        gy1r = int(math.ceil((q[:, 1].max() + pad) / S))
        gy1 = gy1r + int(math.ceil(max_dy))
        if gx1 <= 0 or gy1 <= 0 or gx0 >= W or gy0 >= H:
            return None
        win = np.zeros((gy1 - gy0, gx1 - gx0), np.uint8)
        sx0, sy0 = max(gx0, 0), max(gy0, 0)
        sx1, sy1 = min(gx1, W), min(gy1, H)
        win[sy0 - gy0:sy1 - gy0, sx0 - gx0:sx1 - gx0] = m[sy0:sy1, sx0:sx1]
        big = cv2.resize(win * np.uint8(255), None, fx=S, fy=S,
                         interpolation=cv2.INTER_NEAREST)
        big = cv2.GaussianBlur(big.astype(np.float32) / 255.0, (0, 0), S / 2)
        hr, w = (gy1r - gy0) * S, (gx1 - gx0) * S
        r = np.zeros((hr, w), np.uint8)
        cv2.fillPoly(r, [np.round(q - [gx0 * S, gy0 * S]).astype(np.int32)], 1)
        a = float(r.sum())
        if a == 0:
            return None
        near = cv2.dilate(r, np.ones((2 * S + 1, 2 * S + 1), np.uint8))
        rf, nf = r.astype(np.float32), near.astype(np.float32)
        n = min(int(max_dy * S), big.shape[0] - hr)
        ious = np.zeros(n + 1, np.float32)
        for dy in range(n + 1):
            sl = big[dy:dy + hr]
            inter = float((sl * rf).sum())
            ious[dy] = inter / (a + float((sl * nf).sum()) - inter + 1e-9)
        return ious


def _skip_fp(pr):
    """Фундамент не выводится: не здание или обрезок у нижнего края."""
    return bool(pr.get("_not_building") or pr.get("_drop_fp"))


def _ring_area(ring):
    """Площадь кольца (в квадрате единиц координат) по формуле Гаусса."""
    r = np.asarray(ring, np.float64)
    x, y = r[:, 0], r[:, 1]
    return abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))) / 2


def _nearest_peak(ious, min_iou, start=0, floor=None):
    """
    Первый (ближайший к крыше, не раньше start) максимум совпадения не
    ниже min_iou. Дальние максимумы чаще означают соседнее здание ниже
    по карте, поэтому берется ближний, даже если дальний чуть выше.
    floor задан — поиск идет только по «холму», на котором стоит start:
    если совпадение упало ниже floor, дальше уже другое здание.
    """
    n = len(ious)
    for i in range(start, n):
        if floor is not None and i > start and ious[i] < floor:
            return None
        if (ious[i] >= min_iou and (i == 0 or ious[i] >= ious[i - 1])
                and (i == n - 1 or ious[i] >= ious[i + 1])):
            return i
    return None


def _flat_extend_top(f, roof, flat, pal, others, zoom, gm, min_d_m=3.0,
                     min_run_m=4.5, tol_m=1.0):
    """
    Низкая часть без своей нижней кромки (длинная узкая галерея,
    примыкающая торцом к высокому корпусу того же цвета): ее низ закрыт
    крышей корпуса, боковые стены в проекции Яндекса не видны, и она
    опускается на высоту корпуса — фундамент начинается на 10+ м ниже
    настоящего. Высоту такой части видно только на плоском зуме 16.

    По столбцам (ячейки FlatReference.match): верх плоского здания над
    верхом фундамента. Столбец исправляется, если плоское здание идет
    сплошняком от верха фундамента вверх не меньше чем на min_d_m и
    кончается не выше верха крыши (с допуском tol_m): выше крыши
    фундамента быть не может, а плоское здание, уходящее выше, — это
    сосед за зданием. Чужие фундаменты в полосе — отказ. Подряд идущие
    столбцы шириной не меньше min_run_m дают часть: крыша в этих
    столбцах опускается на медианную высоту части и добавляется к
    фундаменту. Геометрия — по кольцу крыши (точность z21), зум 16
    дает только высоту и границы части.
    """
    S = flat.SUB
    k = 2.0 ** (zoom - flat.zoom)                  # пикселей z21 в пикселе z16
    proj = 2 * ORIGIN_SHIFT / (TILE_SIZE * 2 ** zoom)
    cell_m = gm * k / S                            # м земли в ячейке
    fp = [np.asarray(r, np.float64) for r in f["geometry"]["coordinates"]]
    rf = np.asarray(roof, np.float64)
    lo = np.minimum(fp[0].min(0), rf.min(0))
    hi = np.maximum(fp[0].max(0), rf.max(0))
    q0 = flat._px(np.array([[lo[0], hi[1]], [hi[0], lo[1]]])) * S
    gx0, gy0 = (int(math.floor(v)) - 2 * S for v in q0[0])
    gx1, gy1 = (int(math.ceil(v)) + 2 * S for v in q0[1])
    m = flat._mask(pal)
    H, W = m.shape
    zx0, zy0 = gx0 // S, gy0 // S
    zx1, zy1 = -(-gx1 // S), -(-gy1 // S)
    if zx0 < 0 or zy0 < 0 or zx1 > W or zy1 > H:
        return False
    big = cv2.resize(m[zy0:zy1, zx0:zx1].astype(np.uint8) * np.uint8(255),
                     None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
    big = cv2.GaussianBlur(big.astype(np.float32) / 255.0, (0, 0), S / 2)
    ox, oy = zx0 * S, zy0 * S
    mb = big >= 0.5
    hh, ww = mb.shape

    def ras(rings):
        r = np.zeros((hh, ww), np.uint8)
        pts = [np.round((flat._px(x) * S - [ox, oy]) * 16).astype(np.int32)
               for x in rings]
        cv2.fillPoly(r, pts, 1, shift=4)
        return r

    R = ras([rf]).astype(bool)
    F = ras(fp).astype(bool)
    occ = np.zeros((hh, ww), np.uint8)
    for a, b, g in others:
        if g is f or a[0] > hi[0] or b[0] < lo[0] or a[1] > hi[1] or \
                b[1] < lo[1] - 200:
            continue
        occ |= ras([np.asarray(g["geometry"]["coordinates"][0])])
    cols = np.flatnonzero(R.any(0) & F.any(0))
    if not len(cols):
        return False
    d_min = min_d_m / cell_m
    tol = tol_m / cell_m
    ext = np.full(ww, -1.0)
    # чужой фундамент в полосе (пристройка другой категории, прижатая к
    # части) — не фон: идем сквозь него, но своего плоского здания в
    # полосе должно быть не меньше d_min, а сама полоса из фундамента
    # соседа ничего не берет (см. ниже)
    solid = mb | (occ > 0)
    # столбец без плоского здания вовсе (белая дорожка вдоль крыши, на
    # зуме 16 — линия через все здание) ничего не говорит: такие
    # столбцы не рвут часть, если разрыв не шире ~3 м
    neutral = np.zeros(ww, bool)
    for c in cols:
        tr = int(np.argmax(R[:, c]))
        tf = int(np.argmax(F[:, c]))
        if tf - tr < d_min:
            continue
        if not mb[max(int(tr - tol), 0):int(tf + d_min), c].any():
            neutral[c] = True
            continue
        if tf < 1 or not mb[tf - 1, c]:
            continue
        run = solid[:tf, c][::-1]
        n = int(np.argmin(run)) if not run.all() else tf
        tm = tf - n
        # часть ниже основной вдвое, как в _low_parts: высоту части по
        # зуму 16 видно с точностью ~1 м, и близкие высоты не делятся
        if tm < tr - tol or tm - tr > 0.5 * (tf - tr) or \
                (mb[tm:tf, c] & (occ[tm:tf, c] == 0)).sum() < d_min:
            continue
        ext[c] = max(0.0, tm - tr)
    ok = ext >= 0
    if not ok.any():
        return False
    # Части: исправляемые столбцы с разрывами не шире ~3 м. Разрывы —
    # значки и надписи на зуме 16, белая дорожка вдоль крыши (на зуме
    # 16 — линия через все здание, столбцы без плоского здания вовсе) и
    # размытые края этой линии. Исправляемых столбцов в части — не
    # меньше 60%
    good = ok.copy()
    pos = np.flatnonzero(ok)
    for p0, p1 in zip(pos[:-1], pos[1:]):
        # разрыв: не больше ~2 м «против» и ~5 м всего; соседние
        # столбцы с разной высотой части (больше 1.5 м) — разные части
        if 1 < p1 - p0 <= 5.0 / cell_m and \
                (~neutral[p0 + 1:p1]).sum() <= 2.0 / cell_m and \
                abs(ext[p1] - ext[p0]) * cell_m <= 1.5:
            good[p0:p1] = True
    # скачок высоты между соседними исправляемыми столбцами — граница
    lbl = np.zeros(ww, np.int32)
    n_l = 1
    for c in range(ww):
        if not good[c]:
            continue
        if c and good[c - 1] and not (ok[c] and ok[c - 1] and
                                      abs(ext[c] - ext[c - 1]) * cell_m > 1.5):
            lbl[c] = lbl[c - 1]
        else:
            lbl[c] = n_l
            n_l += 1
    runs = []
    for i in range(1, n_l):
        cs = np.flatnonzero(lbl == i)
        if (cs[-1] - cs[0] + 1) * cell_m < min_run_m or \
                ok[cs].sum() < 0.6 * len(cs):
            continue
        hcell = float(np.median(ext[cs][ext[cs] >= 0]))
        runs.append((cs[0], cs[-1] + 1, hcell))
    if not runs:
        return False
    # геометрия — в пикселях z21 (1/16 px)
    to_px = (lambda r: np.stack([(r[:, 0] + ORIGIN_SHIFT) / proj,
                                 (ORIGIN_SHIFT - r[:, 1]) / proj], 1))
    rp = to_px(rf)
    fpp = [to_px(r) for r in fp]
    allp = np.concatenate([rp] + fpp)
    pad = 4
    bx0, by0 = np.floor(allp.min(0)).astype(int) - pad
    bx1, by1 = np.ceil(allp.max(0)).astype(int) + pad
    hmax = max(r[2] for r in runs) * k / S
    hw, hh2 = bx1 - bx0, by1 - by0 + int(math.ceil(hmax)) + pad
    def draw(dst, rings, val, dy=0.0):
        pts = [np.round((r - [bx0, by0 - dy]) * 16).astype(np.int32)
               for r in rings]
        cv2.fillPoly(dst, pts, val, shift=4)
    out = np.zeros((hh2, hw), np.uint8)
    draw(out, fpp[:1], 1)
    if len(fpp) > 1:
        draw(out, fpp[1:], 0)
    top = np.where(out.any(0), np.argmax(out, axis=0), hh2)
    oth = np.zeros((hh2, hw), np.uint8)
    for a, b, g in others:
        if g is f or a[0] > hi[0] or b[0] < lo[0] or a[1] > hi[1] or \
                b[1] < lo[1] - hmax * proj:
            continue
        draw(oth, [to_px(np.asarray(g["geometry"]["coordinates"][0]))], 1)
    for c0, c1, hcell in runs:
        dy = hcell * k / S
        # ячейки -> столбцы z21 (центры ячеек: (c + ox + 0.5) / S * k)
        x0 = int(round((c0 + ox) / S * k + flat.tx_min * TILE_SIZE * k)) - bx0
        x1 = int(round((c1 + ox) / S * k + flat.tx_min * TILE_SIZE * k)) - bx0
        x0, x1 = max(x0, 0), min(x1, hw)
        if x1 <= x0:
            continue
        part = np.zeros((hh2, hw), np.uint8)
        draw(part, [rp], 1, dy)
        part[:, :x0] = 0
        part[:, x1:] = 0
        # только полоса над фундаментом: остальное крыши в этих столбцах
        # уже в нем
        rows = np.arange(hh2)[:, None]
        part[rows > top[None, :] + 2] = 0
        part[oth > 0] = 0
        out |= part
    cs, hr = cv2.findContours(out, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hr is None:
        return False
    hr = hr[0]
    outer = [i for i, h in enumerate(hr) if h[3] == -1]
    i0 = max(outer, key=lambda i: cv2.contourArea(cs[i]))
    if cv2.contourArea(cs[i0]) < 0.97 * sum(cv2.contourArea(cs[i])
                                            for i in outer):
        return False
    rings = []
    for i in [i0] + [j for j, h in enumerate(hr) if h[3] == i0]:
        r = cv2.approxPolyDP(cs[i], 1.0, True)[:, 0].astype(np.float64)
        if len(r) < 3:
            continue
        r = r + 0.5
        r = grow_polygon(r, 0.5) if i == i0 else 2 * r - grow_polygon(r, 0.5)
        rings.append(r + [bx0, by0])
    if not rings or _ring_self_cross(rings[0]):
        return False
    coords = []
    for r in rings:
        g = [[float(x * proj - ORIGIN_SHIFT), float(ORIGIN_SHIFT - y * proj)]
             for x, y in r]
        g.append(list(g[0]))
        coords.append(g)
    f["geometry"]["coordinates"] = coords
    f["properties"]["_flat_ext"] = round(max(r[2] for r in runs) * cell_m, 2)
    return True


def _open_share(sel, lbl, n, ids, origin, X0, Y0, g, dy):
    """
    Для кусков lbl (1..n-1) внутри sel — доля пикселей, которые после
    подъема на dy пикселей z21 (в крышу) попадают на открытое место
    карты: номер 0 в маске ids (земля, дорога, газон — не здание, не
    стена, не подпись). Пиксели вне маски не считаются.
    """
    yy, xx = np.nonzero(sel)
    gy = Y0 + yy * g + g // 2 - int(round(dy)) - origin[1]
    gx = X0 + xx * g + g // 2 - origin[0]
    H, W = ids.shape[:2]
    inside = (gy >= 0) & (gy < H) & (gx >= 0) & (gx < W)
    lab = lbl[yy, xx]
    bad = np.zeros(len(yy), bool)
    bad[inside] = ids[gy[inside], gx[inside]] == 0
    cnt = np.bincount(lab[inside], minlength=n)
    nb = np.bincount(lab, weights=bad, minlength=n)
    return nb / np.maximum(cnt, 1)


def _fill_occluded(footprints, flat, pals, zoom, gm, min_diff_m=3.0,
                   tol_m=1.5, max_cells=4.0e6, min_area_m2=1.0, min_w_m=0.6,
                   seam_m=0.6, snap=0.85, min_dens=0.75, ids=None,
                   ids_origin=(0, 0), max_open=0.15, rev_m=6.0):
    """
    Части низкого здания, закрытые на карте высоким соседом.

    Яндекс рисует высокое здание T поверх низкого L: поднятая крыша и
    стены T закрывают полосу крыши L. Видимая крыша L опускается на свой
    сдвиг, и закрытая полоса не попадает ни в один фундамент — между
    фундаментами остается дыра или вырез (стилобат под башней, магазины
    вдоль высокого дома). Крыши там действительно нет, поэтому
    достраивается только фундамент.

    Где искать. Все, что T рисует на карте, — его фундамент, протянутый
    вверх на высоту T (крыша и стены). После опускания на сдвиг L это
    фундамент T, протянутый вверх на (h_T - h_L) и вниз на h_L: только
    здесь фундамент L мог потеряться. Достраиваются свободные (ни в
    одном фундаменте) пиксели этой зоны, которые на плоском зуме 16
    закрашены цветом категории L и примыкают к фундаменту L. Дворы и
    проезды на зуме 16 — фон, фундаменты соседей не трогаются, поэтому
    здания не сливаются. Граница достройки — по фундаментам и зоне
    (точность зума 21); если зум 16 подтверждает почти всю свободную
    часть зоны (snap), берется она целиком, иначе — силуэт зума 16
    (точность ~0.5 м). Зона шире на tol_m: высота соседа измерена с
    точностью около метра, а у wall_min — это нижняя граница.

    ids — маска номеров z21 (MaskBuilder.mask, начало ids_origin в
    глобальных пикселях): закрытая часть крыши L на карте должна быть
    под нарисованным зданием (крыша, стена, подпись), а не на открытой
    земле. Кусок достройки, поднятый на сдвиг L, ложится на землю больше
    чем на max_open, — это не закрытая часть, а погрешность силуэта
    зума 16 (кайма вокруг дома во дворе).
    """
    proj = 2 * ORIGIN_SHIFT / (TILE_SIZE * 2 ** zoom)
    k = int(round(2.0 ** (zoom - flat.zoom)))      # пикселей z21 в пикселе z16
    min_diff = min_diff_m / gm
    tol = tol_m / gm
    H16, W16 = flat.img.shape[:2]
    ox16, oy16 = flat.tx_min * TILE_SIZE, flat.ty_min * TILE_SIZE

    def to_px(r):
        r = np.asarray(r, np.float64)
        return np.stack([(r[:, 0] + ORIGIN_SHIFT) / proj,
                         (ORIGIN_SHIFT - r[:, 1]) / proj], 1)

    info = []
    for f in footprints:
        rp = [to_px(r) for r in f["geometry"]["coordinates"]]
        info.append([rp[0].min(0), rp[0].max(0), f])
    ok_src = ("wall", "wall_min", "z16")
    n_done = 0

    def _bb(ft):
        """Рамка внешнего кольца фундамента (пиксели z21)."""
        for lo, hi, f in info:
            if f is ft:
                return lo, hi
        return None
    # сначала обычные пары (сосед выше), потом соседи ниже L: закрытую
    # часть низкого соседа под крышей L сначала достраивает он сам —
    # обратный проход берет только оставшееся
    for rev_pass in (False, True):
        for li, (llo, lhi, fl) in enumerate(info):
            pr = fl["properties"]
            pal = pals.get(pr.get("key") or pr.get("type") or "")
            if not pal or pr.get("edge") or _skip_fp(pr) or \
                    pr.get("shift_src") not in ok_src:
                continue
            hl = float(pr["shift_px"])
            ts = []
            for tlo, thi, ft in info:
                pt = ft["properties"]
                if ft is fl or pt.get("shift_src") not in ok_src or \
                        _skip_fp(pt) or \
                        abs(float(pt["shift_px"]) - hl) < min_diff or \
                        (float(pt["shift_px"]) < hl) != rev_pass:
                    continue
                # up < 0 — сосед НИЖЕ L, но нарисован поверх крыши L (низкий
                # павильон на крыше стилобата): его крыша и стена — дыра в
                # крыше L, после опускания на сдвиг L — вырез в фундаменте L
                # на месте здания L. Зона та же: фундамент соседа, протянутый
                # на (h_T - h_L) .. h_L, только целиком ниже соседа
                up, dn = float(pt["shift_px"]) - hl, hl
                if tlo[0] > lhi[0] + 2 or thi[0] < llo[0] - 2 or \
                        tlo[1] - up > lhi[1] + 2 or thi[1] + dn < llo[1] - 2:
                    continue
                ts.append((ft, up, dn))
            if not ts:
                continue

            def _build(X0, Y0, X1, Y1):
                """Достройка в окне [X0, X1) x [Y0, Y1) (пиксели z21, кратны k).

                Возвращает (кольца EPSG:3395, площадь достройки м2, bbox внешнего
                кольца в пикселях, касания края окна (лево, верх, право, низ))
                или None."""
                g = 1
                while (X1 - X0) * (Y1 - Y0) / (g * g) > max_cells and g < k:
                    g *= 2
                hh, ww = (Y1 - Y0) // g, (X1 - X0) // g
                zx0, zy0 = X0 // k - ox16, Y0 // k - oy16
                zx1, zy1 = X1 // k - ox16, Y1 // k - oy16
                if zx0 < 0 or zy0 < 0 or zx1 > W16 or zy1 > H16:
                    return None

                def ras(rings, dst=None):
                    """Кольца (пиксели z21) -> маска окна (с дырами), OR в dst."""
                    r0 = rings[0]
                    a = np.floor((r0.min(0) - [X0, Y0]) / g).astype(int) - 1
                    b = np.ceil((r0.max(0) - [X0, Y0]) / g).astype(int) + 2
                    a = np.maximum(a, 0)
                    b = np.minimum(b, [ww, hh])
                    out = np.zeros((hh, ww), np.uint8) if dst is None else dst
                    if b[0] <= a[0] or b[1] <= a[1]:
                        return out
                    tmp = np.zeros((b[1] - a[1], b[0] - a[0]), np.uint8)
                    pts = [np.round(((r - [X0, Y0]) / g - a) * 16).astype(np.int32)
                           for r in rings]
                    cv2.fillPoly(tmp, pts[:1], 1, shift=4)
                    if len(pts) > 1:
                        cv2.fillPoly(tmp, pts[1:], 0, shift=4)
                    out[a[1]:b[1], a[0]:b[0]] |= tmp
                    return out

                lr = [to_px(r) for r in fl["geometry"]["coordinates"]]
                own = ras(lr)
                ang_l = _dominant_angle(lr[0])
                occ = np.zeros((hh, ww), np.uint8)
                for tlo, thi, ft in info:
                    if ft is fl or tlo[0] > X1 or thi[0] < X0 or tlo[1] > Y1 or \
                            thi[1] < Y0:
                        continue
                    ras([to_px(r) for r in ft["geometry"]["coordinates"]], occ)
                # зона, где T закрывает L: фундамент T, протянутый вверх и вниз
                zone = np.zeros((hh, ww), np.uint8)
                tall = np.zeros((hh, ww), np.uint8)
                rev = None
                for ft, up, dn in ts:
                    mt = ras([to_px(ft["geometry"]["coordinates"][0])])
                    u, d = int(math.ceil((up + tol) / g)), int(math.ceil((dn + tol) / g))
                    if u >= 0:
                        tall |= mt
                        ker = np.ones((u + d + 1, 1), np.uint8)
                        # dst(y) = max src(y - d .. y + u)
                        zone |= cv2.dilate(mt, ker, anchor=(0, d))
                    elif u + d >= 0 and -u < hh:
                        # то же со сдвигом: tmp(y) = max src(y - d - u .. y),
                        # dst(y) = tmp(y + u)
                        ker = np.ones((u + d + 1, 1), np.uint8)
                        tmp = cv2.dilate(mt, ker, anchor=(0, u + d))
                        if rev is None:
                            rev = np.zeros((hh, ww), np.uint8)
                        rev[-u:] |= tmp[:hh + u]
                if rev is not None:
                    # низкий сосед на крыше L закрывает ВЫРЕЗ или дыру крыши
                    # L: она внутри закрытия фундамента L (радиус rev_m).
                    # Снаружи, вдоль прямой кромки крыши L, закрытой части L
                    # нет — там может быть только сам сосед (его достраивает
                    # обычный проход) или кайма силуэта зума 16
                    # закрытие большим радиусом дорогое: только в рамке
                    # обратной зоны и на сетке ~r_c / 8
                    ys, xs = np.nonzero(rev)
                    if len(ys):
                        r_c = max(1, int(round(rev_m / (gm * g))))
                        sc = max(1, r_c // 8)
                        m = 2 * r_c + sc
                        y0, y1 = max(ys.min() - m, 0), min(ys.max() + m + 1, hh)
                        x0, x1 = max(xs.min() - m, 0), min(xs.max() + m + 1, ww)
                        sub = own[y0:y1, x0:x1]
                        hs, ws = -(-(y1 - y0) // sc), -(-(x1 - x0) // sc)
                        small = cv2.resize(sub, (ws, hs),
                                           interpolation=cv2.INTER_AREA) > 0
                        rr = max(1, r_c // sc)
                        small = cv2.morphologyEx(
                            small.astype(np.uint8), cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(
                                cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1)),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
                        hull = cv2.resize(small, (ws * sc, hs * sc),
                                          interpolation=cv2.INTER_NEAREST)
                        zone[y0:y1, x0:x1] |= rev[y0:y1, x0:x1] & \
                            hull[:y1 - y0, :x1 - x0]
                gap = (occ == 0) & (own == 0)
                free = (zone > 0) & gap
                if not free.any():
                    return None
                m16 = flat._mask(pal)[zy0:zy1, zx0:zx1].astype(np.float32)
                zone16 = cv2.resize(free.astype(np.float32), (zx1 - zx0, zy1 - zy0),
                                    interpolation=cv2.INTER_AREA) >= 0.5
                m16 = _label_fill16(m16, flat.img[zy0:zy1, zx0:zx1], zone16,
                                    ang_l, min_dens)
                raw16 = cv2.resize(m16, None, fx=k // g, fy=k // g,
                                   interpolation=cv2.INTER_NEAREST)[:hh, :ww] > 0
                # размытие на ~полпикселя зума 16: силуэт без ступенек пикселей
                m16 = cv2.GaussianBlur(m16, (0, 0), 0.6)
                z16 = cv2.resize(m16, None, fx=k // g, fy=k // g,
                                 interpolation=cv2.INTER_LINEAR)[:hh, :ww] >= 0.5
                cand = (free & z16).astype(np.uint8)
                # надписи и значки зума 16 (номер дома поперек здания) выгрызают
                # из силуэта буквы: закрытие на ~1.5 пикселя зума 16, высокий
                # сосед считается заполненным — так закрываются и выгрызы у его
                # края
                d16 = max(3, int(round(1.5 * k / g)) | 1)
                cl = cv2.morphologyEx(cand | tall, cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                (d16, d16)))
                cand = ((cl > 0) & free).astype(np.uint8)
                # отростки уже пикселя зума 16 — шум силуэта (края надписей,
                # значков), а не часть здания
                r_open = max(1, int(round(min_w_m / 2 / (gm * g))),
                             int(round(0.5 * k / g)))
                cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * r_open + 1, 2 * r_open + 1)))
                # пустой кандидат — еще не отказ: клин уже ~1.3 м вдоль слегка
                # повернутой стороны высокого соседа открытие убирает целиком,
                # а его закрывает правило шва ниже
                min_cells = min_area_m2 / (gm * g) ** 2
                if cand.any():
                    touch = cv2.dilate(own, np.ones((3, 3), np.uint8)) > 0
                    na, la, sa, _ = cv2.connectedComponentsWithStats(
                        cand, connectivity=8)
                    keep = np.zeros(na, bool)
                    keep[np.unique(la[touch & (la > 0)])] = True
                    keep[0] = False
                    keep &= sa[:, cv2.CC_STAT_AREA] >= min_cells
                    add = keep[la]
                else:
                    add = np.zeros((hh, ww), bool)
                if add.any():
                    # свободная часть зоны почти вся подтверждена зумом 16 — берем
                    # ее целиком: ее границы точнее силуэта зума 16
                    nb, lb = cv2.connectedComponents(free.astype(np.uint8),
                                                     connectivity=8)
                    hit = np.bincount(lb[add], minlength=nb)
                    tot = np.bincount(lb.ravel(), minlength=nb)
                    whole = (hit >= snap * np.maximum(tot, 1)) & (hit > 0)
                    whole[0] = False
                    add |= whole[lb]
                    # кусок достройки должен быть зданием на зуме 16 почти
                    # сплошь: во дворе цвет категории дают лишь отдельные пиксели
                    # (серые дорожки, тени), а закрытие и привязка к зоне
                    # растягивают их на весь двор
                    nc, lc = cv2.connectedComponents(add.astype(np.uint8),
                                                     connectivity=8)
                    dens = np.bincount(lc[add], weights=raw16[add], minlength=nc) / \
                        np.maximum(np.bincount(lc[add], minlength=nc), 1)
                    ok_c = dens >= min_dens
                    # кайма вокруг фундамента шириной около пикселя зума 16 — его
                    # погрешность (здание занимает пиксели целиком), а не
                    # закрытая часть: кусок должен быть где-то толще ~1.5 пикселя
                    # зума 16 (~2 м); узкие щели до высокого соседа закрывает шов
                    d1 = int(round(1.5 * k / g)) | 1
                    thick = cv2.morphologyEx(add.astype(np.uint8), cv2.MORPH_OPEN,
                                             cv2.getStructuringElement(
                                                 cv2.MORPH_ELLIPSE, (d1, d1))) > 0
                    big = np.zeros(nc, bool)
                    big[np.unique(lc[thick])] = True
                    ok_c &= big
                    if ids is not None:
                        ok_c &= _open_share(add, lc, nc, ids, ids_origin,
                                            X0, Y0, g, hl) <= max_open
                    ok_c[0] = False
                    add = ok_c[lc]
                # шов уже ~1 м между фундаментом L и высоким соседом (боковая
                # грань слегка повернутого дома закрывает узкий клин крыши L,
                # светлая обводка на стыке крыш): зум 16 такую ширину не
                # различает, поэтому достаточно здания рядом
                r_seam = max(1, int(round(seam_m / (gm * g))))
                ker = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * r_seam + 1, 2 * r_seam + 1))
                near16 = cv2.dilate(z16.astype(np.uint8),
                                    np.ones((k // g + 1, k // g + 1), np.uint8)) > 0
                # в зоне закрытия (клин предсказан геометрией) номер дома или
                # значок зума 16 часто стоит как раз на узкой пристройке и
                # гасит ее цвет: достаточно значка или надписи (насыщенный или
                # темный пиксель) рядом. Просто здание в 2 пикселях зума 16 —
                # слишком мягко: во дворе шов разливался вокруг низкого дома
                img16 = flat.img[zy0:zy1, zx0:zx1].astype(np.int16)
                mk16 = (((img16.max(2) - img16.min(2)) >= 80) |
                        ((img16.max(2) < 200) & (img16.max(2) > 0)))
                mk16 = cv2.dilate(mk16.astype(np.uint8), np.ones((3, 3), np.uint8))
                mk16 = cv2.resize(mk16, None, fx=k // g, fy=k // g,
                                  interpolation=cv2.INTER_NEAREST)[:hh, :ww] > 0
                near16 |= (zone > 0) & mk16
                ownadd = (own > 0).astype(np.uint8) | add.astype(np.uint8)
                # только между зданиями — закрытие объединения отрезками по
                # горизонтали и вертикали: у торцов полоса близости к обоим
                # не выпирает «ушами» наружу, а во внешнем углу, где стена L
                # сходится с кромкой соседа, не появляется галтель (круглое
                # закрытие ее давало, и на стыке выходил острый угол)
                both = ownadd | tall
                n2 = 2 * r_seam + 1
                betw = (cv2.morphologyEx(both, cv2.MORPH_CLOSE,
                                         np.ones((1, n2), np.uint8)) |
                        cv2.morphologyEx(both, cv2.MORPH_CLOSE,
                                         np.ones((n2, 1), np.uint8))) > 0
                seam = gap & ~add & near16 & betw & \
                    (cv2.dilate(ownadd, ker) > 0) & (cv2.dilate(tall, ker) > 0)
                if ids is not None and seam.any():
                    ns, ls = cv2.connectedComponents(seam.astype(np.uint8),
                                                     connectivity=8)
                    ok_s = _open_share(seam, ls, ns, ids, ids_origin, X0, Y0, g,
                                       hl) <= 0.5
                    # отдельные крошки шва (галтели во внешних углах, где
                    # стена L сходится с фундаментом соседа) — не шов: шов
                    # тянется вдоль стороны, это метры, а не доли м2
                    ok_s &= np.bincount(ls.ravel(), minlength=ns) >= min_cells
                    ok_s[0] = False
                    seam = ok_s[ls]
                add |= seam
                if add.sum() < min_cells:
                    return None
                add = _straighten_add(add, own, gap, ang_l, gm * g, min_cells)
                new = ((own > 0) | add).astype(np.uint8)
                # стыки кусков достройки (силуэт зума 16, шов) без щелей и
                # зубцов — только рядом с достройкой: закрытие всего
                # фундамента скругляло галтелями его внутренние углы вдали
                # от нее (у крыльца, на уступах)
                cl = cv2.morphologyEx(new, cv2.MORPH_CLOSE, ker) > 0
                new[cl & gap & (cv2.dilate(add.astype(np.uint8), ker) > 0)] = 1
                # и без усиков в пиксель-два у концов шва (острый угол кольца)
                r_sp = max(1, int(round(0.1 / (gm * g))))
                op = cv2.morphologyEx(new, cv2.MORPH_OPEN, cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * r_sp + 1, 2 * r_sp + 1))) > 0
                new[gap & ~op] = 0
                cs, hr = cv2.findContours(new, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                if hr is None:
                    return None
                hr = hr[0]
                outer = [i for i, h in enumerate(hr) if h[3] == -1]
                i0 = max(outer, key=lambda i: cv2.contourArea(cs[i]))
                if cv2.contourArea(cs[i0]) < 0.97 * sum(cv2.contourArea(cs[i])
                                                        for i in outer):
                    return None
                rings = []
                for i in [i0] + [j for j, h in enumerate(hr) if h[3] == i0]:
                    r = cv2.approxPolyDP(cs[i], 1.0, True)[:, 0].astype(np.float64)
                    if len(r) < 3 or (i != i0 and cv2.contourArea(
                            r.astype(np.float32)) * (gm * g) ** 2 < min_area_m2):
                        continue
                    r = r + 0.5
                    r = grow_polygon(r, 0.5) if i == i0 else \
                        2 * r - grow_polygon(r, 0.5)
                    if i != i0 and _ring_self_cross(r):
                        continue
                    rings.append(r * g + [X0, Y0])
                if not rings or _ring_self_cross(rings[0]):
                    return None
                coords = []
                for r in rings:
                    c = [[float(x * proj - ORIGIN_SHIFT), float(ORIGIN_SHIFT - y * proj)]
                         for x, y in r]
                    c.append(list(c[0]))
                    coords.append(c)
                # достройка уперлась в край окна — возможно, обрезана им
                sides = (bool(add[:, 0].any()), bool(add[0, :].any()),
                         bool(add[:, -1].any()), bool(add[-1, :].any()))
                return (coords, float(add.sum()) * (gm * g) ** 2,
                        (rings[0].min(0), rings[0].max(0)),
                        sides if any(sides) else None)

            pad = max(max(u, d) for _, u, d in ts) + tol + 8
            # окно кратно пикселю зума 16 — зум 16 ложится на сетку окна
            # простым увеличением
            X0 = int(math.floor((llo[0] - pad) / k)) * k
            Y0 = int(math.floor((llo[1] - pad) / k)) * k
            X1 = int(math.ceil((lhi[0] + pad) / k)) * k
            Y1 = int(math.ceil((lhi[1] + pad) / k)) * k
            # pad — запас только по высоте соседа. Закрытая часть L тянется
            # вдоль фундамента T сколько угодно далеко (пристройка вдоль
            # длинного дома): если достройка уперлась в край окна, окно
            # расширяется в эту сторону до границ зоны всех T и считается
            # заново — иначе прямой срез по сетке окна
            ZX0 = min([X0] + [int(math.floor((tl[0] - tol - 8) / k)) * k
                              for tl in (_bb(ft)[0] for ft, _, _ in ts)])
            ZX1 = max([X1] + [int(math.ceil((th[0] + tol + 8) / k)) * k
                              for th in (_bb(ft)[1] for ft, _, _ in ts)])
            ZY0 = min([Y0] + [int(math.floor((_bb(ft)[0][1] - u - tol - 8) / k)) * k
                              for ft, u, _ in ts])
            ZY1 = max([Y1] + [int(math.ceil((_bb(ft)[1][1] + d + tol + 8) / k)) * k
                              for ft, _, d in ts])
            ZX0, ZY0 = max(ZX0, ox16 * k), max(ZY0, oy16 * k)
            ZX1, ZY1 = min(ZX1, (ox16 + W16) * k), min(ZY1, (oy16 + H16) * k)
            res = _build(X0, Y0, X1, Y1)
            if res is not None and res[3]:
                t = res[3]
                win2 = (ZX0 if t[0] else X0, ZY0 if t[1] else Y0,
                        ZX1 if t[2] else X1, ZY1 if t[3] else Y1)
                if win2 != (X0, Y0, X1, Y1):
                    res2 = _build(*win2)
                    if res2 is not None:
                        res = res2
            if res is None:
                continue
            coords, area, rlo, rhi = res[0], res[1], res[2][0], res[2][1]
            fl["geometry"]["coordinates"] = coords
            pr["_occ_ext"] = round(pr.get("_occ_ext", 0.0) + area, 1)
            info[li][0], info[li][1] = rlo, rhi
            n_done += 1

    return n_done


def _bld16(flat, pals):
    """Здание на зуме 16 — цвет любой категории с надежными зданиями."""
    bld16 = None
    for pal in pals.values():
        m = flat._mask(pal)
        bld16 = m.copy() if bld16 is None else (bld16 | m)
    return bld16


def _b16_win(flat, bld16, zx0, zy0, zx1, zy1, f, hh, ww, blur=True):
    """
    Силуэт зданий зума 16 в окне, растянутый в f раз (до шага растра
    окна). Щель уже пикселя зума 16 попадает на обводку между зданиями
    (смесь двух цветов, ни одна палитра), а номер дома или значок гасит
    цвет — поэтому размытие на полпикселя, а значки и надписи
    (насыщенный или темный пиксель) считаются зданием. Проезд в 2 пикселя
    зума 16 и шире после размытия остается фоном: при радиусе 0.6
    пикселя середина обводки в 1 пиксель между зданиями дает ~0.33,
    середина проезда в 2 пикселя — ~0.17. blur=False — без размытия
    (строгая проверка: пиксель зума 16 целиком цвета здания).
    """
    img16 = flat.img[zy0:zy1, zx0:zx1].astype(np.int16)
    b16 = bld16[zy0:zy1, zx0:zx1] | \
        ((img16.max(2) - img16.min(2)) >= 80) | \
        ((img16.max(2) < 200) & (img16.max(2) > 0))
    if not blur:
        return cv2.resize(b16.astype(np.uint8), None, fx=f, fy=f,
                          interpolation=cv2.INTER_NEAREST)[:hh, :ww] > 0
    b16 = cv2.GaussianBlur(b16.astype(np.float32), (0, 0), 0.6)
    return cv2.resize(b16, None, fx=f, fy=f,
                      interpolation=cv2.INTER_LINEAR)[:hh, :ww] >= 0.25


def _redraw_add(fn, own, add, busy, X0, Y0, g, gm, proj, smooth_m,
                min_area_m2):
    """
    Добавляет к фундаменту fn пиксели add (растр окна с началом X0, Y0 в
    пикселях z21 и шагом g; own — растр fn, busy — все фундаменты) и
    перерисовывает контур. Возвращает (кольца в пикселях z21, площадь
    добавки м2) или None, если добавка пропала после сглаживания или
    контур не получился.
    """
    # концы полосы — клинья между кромками N и S: острые кончики и
    # зазубрины у стыка с контуром N срезаются (открытие с радиусом
    # r_sp — только по добавке, контур N не трогается), выемки до
    # соседних фундаментов у добавки закрываются
    r_sp = max(1, int(round(smooth_m / (gm * g))))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                    (2 * r_sp + 1, 2 * r_sp + 1))
    new = ((own > 0) | add).astype(np.uint8)
    near = cv2.dilate(add.astype(np.uint8), ker) > 0
    cl = cv2.morphologyEx(new, cv2.MORPH_CLOSE, ker) > 0
    new[cl & ~busy & near] = 1
    op = cv2.morphologyEx(new, cv2.MORPH_OPEN, ker) > 0
    new[(new > 0) & ~op & (own == 0)] = 0
    add = (new > 0) & (own == 0)
    if add.sum() * (gm * g) ** 2 < min_area_m2:
        return None
    cs, hr = cv2.findContours(new, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hr is None:
        return None
    hr = hr[0]
    outer = [i for i, h in enumerate(hr) if h[3] == -1]
    i0 = max(outer, key=lambda i: cv2.contourArea(cs[i]))
    if cv2.contourArea(cs[i0]) < 0.97 * sum(cv2.contourArea(cs[i])
                                            for i in outer):
        return None
    rings = []
    for i in [i0] + [j for j, h in enumerate(hr) if h[3] == i0]:
        r = cv2.approxPolyDP(cs[i], 1.0, True)[:, 0].astype(np.float64)
        if len(r) < 3 or (i != i0 and cv2.contourArea(
                r.astype(np.float32)) * (gm * g) ** 2 < min_area_m2):
            continue
        r = r + 0.5
        r = grow_polygon(r, 0.5) if i == i0 else \
            2 * r - grow_polygon(r, 0.5)
        if i != i0 and _ring_self_cross(r):
            continue
        rings.append(r * g + [X0, Y0])
    if not rings or _ring_self_cross(rings[0]):
        return None
    coords = []
    for r in rings:
        c = [[float(x * proj - ORIGIN_SHIFT), float(ORIGIN_SHIFT - y * proj)]
             for x, y in r]
        c.append(list(c[0]))
        coords.append(c)
    fn["geometry"]["coordinates"] = coords
    return rings, round(float(add.sum()) * (gm * g) ** 2, 1)


def _close_adjacent(footprints, flat, pals, zoom, gm, ids=None,
                    ids_origin=(0, 0), tol_m=0.4, max_gap_m=3.0,
                    min_w_m=0.6, min_area_m2=1.0, min_z16=0.7, max_open=0.15,
                    min_len_m=1.5, smooth_m=0.3, max_cells=4.0e6):
    """
    Щель между фундаментами примыкающих зданий разной высоты.

    Яндекс рисует южное здание S поверх северного N: поднятая крыша S
    закрывает полосу высотой h_S над фундаментом S. Если в этой полосе —
    нижняя часть стены N (магазин под домом), стена N видна не до земли,
    и фундамент N недоезжает до S на h_S; если там край крыши N (N ниже
    S), видимая крыша N обрезана, и фундамент N кончается на (h_S - h_N)
    выше S. В обоих случаях на месте общей стены остается щель ровной
    ширины, и это недостающая часть именно северного фундамента.
    _fill_occluded закрывает такие щели только при разнице высот от 3 м и
    по цвету категории низкого здания; здесь — остаток геометрически.

    Щель заливается в N там, где в столбце ниже фундамента N свободный
    отрезок не длиннее h_S + tol_m (и max_gap_m), а ниже — фундамент S.
    Проверки, что это не проезд: на плоском зуме 16 там здание (цвет
    одной из категорий, проезд и двор — фон), а на карте z21 место щели
    закрыто нарисованным зданием (не земля, ids != 0). Кусок должен быть
    где-то шире min_w_m: волосяные щели при обычном масштабе не видны,
    а перерисовка контура ради них только добавляет вершин.
    """
    if not pals:
        return 0
    proj = 2 * ORIGIN_SHIFT / (TILE_SIZE * 2 ** zoom)
    k = int(round(2.0 ** (zoom - flat.zoom)))      # пикселей z21 в пикселе z16
    tol = tol_m / gm
    H16, W16 = flat.img.shape[:2]
    ox16, oy16 = flat.tx_min * TILE_SIZE, flat.ty_min * TILE_SIZE
    bld16 = _bld16(flat, pals)

    def to_px(r):
        r = np.asarray(r, np.float64)
        return np.stack([(r[:, 0] + ORIGIN_SHIFT) / proj,
                         (ORIGIN_SHIFT - r[:, 1]) / proj], 1)

    info = []
    for f in footprints:
        p0 = to_px(f["geometry"]["coordinates"][0])
        info.append([p0.min(0), p0.max(0), f])
    n_done = 0
    for ni, (nlo, nhi, fn) in enumerate(info):
        pn = fn["properties"]
        if _skip_fp(pn):
            continue
        ss = []
        for slo, shi, fs in info:
            ps = fs["properties"]
            if fs is fn or _skip_fp(ps):
                continue
            d = min(float(ps.get("shift_px") or 0.0), max_gap_m / gm) + tol
            if d <= tol or slo[0] > nhi[0] or shi[0] < nlo[0] or \
                    slo[1] > nhi[1] + d or shi[1] < nlo[1]:
                continue
            ss.append((fs, d))
        if not ss:
            continue
        dmax = max(d for _, d in ss)
        X0 = int(math.floor((nlo[0] - 4) / k)) * k
        Y0 = int(math.floor((nlo[1] - 4) / k)) * k
        X1 = int(math.ceil((nhi[0] + 4) / k)) * k
        Y1 = int(math.ceil((nhi[1] + dmax + 4) / k)) * k
        zx0, zy0 = X0 // k - ox16, Y0 // k - oy16
        zx1, zy1 = X1 // k - ox16, Y1 // k - oy16
        if zx0 < 0 or zy0 < 0 or zx1 > W16 or zy1 > H16:
            continue
        g = 1
        while (X1 - X0) * (Y1 - Y0) / (g * g) > max_cells and g < k:
            g *= 2
        hh, ww = (Y1 - Y0) // g, (X1 - X0) // g

        def ras(rings, dst, val):
            pts = [np.round(((r - [X0, Y0]) / g) * 16).astype(np.int32)
                   for r in rings]
            cv2.fillPoly(dst, pts[:1], val, shift=4)
            if len(pts) > 1:
                cv2.fillPoly(dst, pts[1:], 0, shift=4)

        # 0 — свободно, 1 — N, 2.. — соседи S (по порядку ss), 255 — прочие
        lab = np.zeros((hh, ww), np.uint8)
        tmp = None

        def put(ft, val):
            # здание без дворов рисуется прямо в lab; с дворами — через
            # промежуточную маску, иначе двор стер бы чужие пиксели
            nonlocal tmp
            rings = [to_px(r) for r in ft["geometry"]["coordinates"]]
            if len(rings) == 1:
                ras(rings, lab, val)
                return
            if tmp is None:
                tmp = np.zeros((hh, ww), np.uint8)
            else:
                tmp[:] = 0
            ras(rings, tmp, 1)
            lab[tmp > 0] = val

        for tlo, thi, ft in info:
            if ft is fn or tlo[0] > X1 or thi[0] < X0 or tlo[1] > Y1 or \
                    thi[1] < Y0:
                continue
            put(ft, 255)
        for j, (fs, _) in enumerate(ss[:250]):
            put(fs, 2 + j)
        own = np.zeros((hh, ww), np.uint8)
        ras([to_px(r) for r in fn["geometry"]["coordinates"]], own, 1)
        lab[own > 0] = 1
        # в каждом столбце: ближайшее занятое сверху и снизу
        rows = np.arange(hh)[:, None]
        busy = lab > 0
        up = np.maximum.accumulate(np.where(busy, rows, -1), axis=0)
        dn = np.minimum.accumulate(np.where(busy, rows, hh)[::-1], axis=0)[::-1]
        cols = np.arange(ww)[None, :]
        lab_up = np.where(up >= 0, lab[np.clip(up, 0, hh - 1), cols], 0)
        lab_dn = np.where(dn < hh, lab[np.clip(dn, 0, hh - 1), cols], 0)
        run = (dn - up - 1) * g
        dlim = np.zeros(256, np.float64)
        for j, (_, d) in enumerate(ss[:250]):
            dlim[2 + j] = d
        cand = (~busy) & (lab_up == 1) & (lab_dn >= 2) & (lab_dn < 255) & \
            (run <= dlim[lab_dn])
        # только полосы, протяженные по горизонтали: щель от разницы высот
        # идет вдоль общей стены, сдвиг крыши — по вертикали. Вдоль крутой
        # (почти вертикальной) стены столбец режет щель наискось, отрезки
        # то короче, то длиннее предела — получались иглы и шипы контура
        n_h = max(3, int(round(min_len_m / (gm * g))))
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN,
                                np.ones((1, n_h), np.uint8)) > 0
        if not cand.any():
            continue
        na, la, sa, _ = cv2.connectedComponentsWithStats(
            cand.astype(np.uint8), connectivity=8)
        # ширина куска (наибольший отрезок по столбцу)
        wmax = np.zeros(na)
        np.maximum.at(wmax, la[cand], run[cand])
        ok = (wmax * gm >= min_w_m) & \
            (sa[:, cv2.CC_STAT_AREA] * (gm * g) ** 2 >= min_area_m2)
        ok[0] = False
        if not ok.any():
            continue
        # зум 16: здание. Щель уже пикселя зума 16 попадает на обводку
        # между зданиями (смесь двух цветов, ни одна палитра), а номер дома
        # или значок гасит цвет — поэтому силуэт с размытием на полпикселя
        # (как в _fill_occluded), а значки и надписи (насыщенный или
        # темный пиксель) считаются зданием. Проезд в 2 пикселя зума 16 и
        # шире после размытия остается фоном: при радиусе 0.6 пикселя
        # середина обводки в 1 пиксель между зданиями дает ~0.33, середина
        # проезда в 2 пикселя — ~0.17
        b16 = _b16_win(flat, bld16, zx0, zy0, zx1, zy1, k // g, hh, ww)
        sh = np.bincount(la[cand], weights=b16[cand], minlength=na) / \
            np.maximum(np.bincount(la[cand], minlength=na), 1)
        ok &= sh >= min_z16
        if ids is not None and ok.any():
            ok &= _open_share(cand, la, na, ids, ids_origin, X0, Y0, g,
                              0.0) <= max_open
        ok[0] = False
        if not ok.any():
            continue
        add = ok[la]
        res = _redraw_add(fn, own, add, busy, X0, Y0, g, gm, proj,
                          smooth_m, min_area_m2)
        if res is None:
            continue
        rings, area = res
        pn["_adj_ext"] = area
        info[ni][0], info[ni][1] = rings[0].min(0), rings[0].max(0)
        n_done += 1
    return n_done


def _narrow_seams(fn, near, lab, busy, dfp, rr, step_m, min_side_m,
                  max_open, ids, ids_origin, X0, Y0, g, pn, min_dh=0.5):
    """
    Узкие щели (закрытие объединения фундаментов кругом радиуса rr
    пикселей окна) между фундаментом N (номер 1 в lab) и соседом, без
    земли на карте z21 — для _close_seams. Кусок берется, если он
    граничит с N и соседом (самая длинная из остальных границ), с
    каждым не короче min_side_m, доля земли (номер 0 маски ids) в нем не больше max_open,
    и он достается N, если N ниже соседа больше чем на min_dh м (стену
    или крышу низкого закрывает высокий). Возвращает растр добавки или
    None.
    """
    hh, ww = lab.shape
    dil = dfp <= rr
    cand = (cv2.distanceTransform(dil.astype(np.uint8), cv2.DIST_L2, 5) > rr) \
        & ~busy
    if not cand.any():
        return None
    na, la = cv2.connectedComponents(cand.astype(np.uint8), connectivity=4)
    nlab = len(near) + 2
    cnt = np.zeros((na, nlab), np.int64)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        a = la[max(0, -dy):hh - max(0, dy), max(0, -dx):ww - max(0, dx)]
        b = lab[max(0, dy):hh - max(0, -dy), max(0, dx):ww - max(0, -dx)]
        m = (a > 0) & (b > 0)
        np.add.at(cnt, (a[m], b[m].astype(np.int64)), 1)
    side = cnt * step_m
    hgt = np.array([0.0, float(pn.get("shift_m") or 0.0)] +
                   [float(t[2]["properties"].get("shift_m") or 0.0)
                    for t in near])
    out = None
    op = _open_share(cand, la, na, ids, ids_origin, X0, Y0, g, 0.0)
    for c in range(1, na):
        row = side[c]
        if row[1] < min_side_m or op[c] > max_open:
            continue
        # сосед — самая длинная граница кроме N (у конца щели она может
        # коснуться и третьего здания)
        oth = row.copy()
        oth[:2] = 0
        other = int(np.argmax(oth))
        if oth[other] < min_side_m:
            continue
        # при равных сдвигах щель закрыта поднятой крышей южного соседа —
        # это может быть и настоящий проход (между рядами гаражей
        # одной высоты), поэтому только N заметно ниже соседа
        if hgt[1] > hgt[other] - min_dh:
            continue
        comp = la == c
        if out is None:
            out = np.zeros((hh, ww), bool)
        out |= comp
    return out


def _close_seams(footprints, flat, pals, zoom, gm, ids=None,
                 ids_origin=(0, 0), max_gap_m=3.6, min_w_m=0.6,
                 min_side_m=1.0, min_area_m2=1.0, min_z16=0.7,
                 max_open=0.15, smooth_m=0.3, max_cells=4.0e6,
                 core_m=0.9, min_core16=0.65, narrow_m=1.3,
                 narrow_side_m=3.0, narrow_open=0.05):
    """
    Щель вдоль крутой (почти вертикальной) общей стены соседних зданий.

    _close_adjacent закрывает щели по столбцам — те, что идут вдоль
    горизонтальной общей стены (сдвиг крыши вертикален). Вдоль крутой
    общей стены щель другого происхождения: кромка крыши высокого дома
    там неровная (узкие уступы фасада и полоски видимой стены врезаются в
    крышу), фундамент повторяет эти уступы, а фундамент соседа кончается
    у кромки поднятой крыши высокого. Остаются вырезы 1–2 м шириной между
    двумя фундаментами, хотя на зуме 16 здание сплошное.

    Кандидаты — пиксели, которые добавляет закрытие объединения
    фундаментов окружностью радиусом max_gap_m / 2 (щели уже max_gap_m),
    связными кусками. Кусок берется, только если:
    - граничит с двумя разными фундаментами, с каждым не короче min_side_m
      (внешние вогнутые углы и выемки одного здания не трогаются);
    - где-то шире min_w_m и больше min_area_m2 (волосяные щели не видны,
      скругления в углах между домами — тоже);
    - на зуме 16 там здание (проход между домами шире ~2 пикселей z16 —
      фон, см. _b16_win), а на карте z21 место закрыто нарисованным
      зданием (не земля): настоящий проход между соседями по
      горизонтали виден на карте землей, его крыши не закрывают.
    Кусок отдается соседу с более длинной общей границей (при равенстве —
    более низкому: щель лежит в закрытой части низкого здания), так что
    фундаменты смыкаются, но не сливаются в один.

    Узкая щель (уже narrow_m, вдоль обоих фундаментов не короче
    narrow_side_m) закрывается и без зума 16, если на карте z21 в ней
    земли почти нет (не больше narrow_open): ее закрывает стена высокого
    соседа или крыша, а на зуме 16 щель в 1 м попадает на обводку между
    зданиями или на фон между пикселями и проверку не проходит. У
    настоящих проходов между гаражами и киосками той же ширины в щели
    видна земля (доля 0.25-0.9).
    """
    if not pals:
        return 0
    proj = 2 * ORIGIN_SHIFT / (TILE_SIZE * 2 ** zoom)
    k = int(round(2.0 ** (zoom - flat.zoom)))      # пикселей z21 в пикселе z16
    H16, W16 = flat.img.shape[:2]
    ox16, oy16 = flat.tx_min * TILE_SIZE, flat.ty_min * TILE_SIZE
    bld16 = _bld16(flat, pals)
    rad = max_gap_m / 2.0 / gm

    def to_px(r):
        r = np.asarray(r, np.float64)
        return np.stack([(r[:, 0] + ORIGIN_SHIFT) / proj,
                         (ORIGIN_SHIFT - r[:, 1]) / proj], 1)

    info = []
    for f in footprints:
        if _skip_fp(f["properties"]):
            continue
        p0 = to_px(f["geometry"]["coordinates"][0])
        info.append([p0.min(0), p0.max(0), f])
    n_done = 0
    for ni, (nlo, nhi, fn) in enumerate(info):
        pn = fn["properties"]
        mg = 3 * rad + 8
        near = [t for t in info if t[2] is not fn and
                t[0][0] <= nhi[0] + 2 * rad and t[1][0] >= nlo[0] - 2 * rad
                and t[0][1] <= nhi[1] + 2 * rad and
                t[1][1] >= nlo[1] - 2 * rad]
        if not near:
            continue
        X0 = int(math.floor((nlo[0] - mg) / k)) * k
        Y0 = int(math.floor((nlo[1] - mg) / k)) * k
        X1 = int(math.ceil((nhi[0] + mg) / k)) * k
        Y1 = int(math.ceil((nhi[1] + mg) / k)) * k
        zx0, zy0 = X0 // k - ox16, Y0 // k - oy16
        zx1, zy1 = X1 // k - ox16, Y1 // k - oy16
        if zx0 < 0 or zy0 < 0 or zx1 > W16 or zy1 > H16:
            continue
        g = 1
        while (X1 - X0) * (Y1 - Y0) / (g * g) > max_cells and g < k:
            g *= 2
        hh, ww = (Y1 - Y0) // g, (X1 - X0) // g

        def ras(rings, dst, val):
            pts = [np.round(((r - [X0, Y0]) / g) * 16).astype(np.int32)
                   for r in rings]
            cv2.fillPoly(dst, pts[:1], val, shift=4)
            if len(pts) > 1:
                cv2.fillPoly(dst, pts[1:], 0, shift=4)

        # 0 — свободно, 1 — N, 2.. — соседи (по порядку near)
        lab = np.zeros((hh, ww), np.uint16)
        tmp = None
        for j, t in enumerate(near[:60000]):
            rings = [to_px(r) for r in t[2]["geometry"]["coordinates"]]
            if len(rings) == 1:
                # без дворов — прямо в lab (с дворами через маску: двор
                # стер бы пиксели других зданий)
                ras(rings, lab, 2 + j)
                continue
            if tmp is None:
                tmp = np.zeros((hh, ww), np.uint8)
            else:
                tmp[:] = 0
            ras(rings, tmp, 1)
            lab[tmp > 0] = 2 + j
        own = np.zeros((hh, ww), np.uint8)
        ras([to_px(r) for r in fn["geometry"]["coordinates"]], own, 1)
        lab[own > 0] = 1
        busy = lab > 0
        # закрытие кругом через карты расстояний: время не зависит от
        # радиуса (морфология ядром в 2 r пикселей — секунды на ячейку)
        rr = rad / g
        dfp = cv2.distanceTransform((~busy).astype(np.uint8), cv2.DIST_L2, 5)
        dil = dfp <= rr
        cand = (cv2.distanceTransform(dil.astype(np.uint8), cv2.DIST_L2,
                                      5) > rr) & ~busy
        if not cand.any():
            continue
        extra = None
        if ids is not None:
            extra = _narrow_seams(fn, near, lab, busy, dfp,
                                  narrow_m / 2.0 / (gm * g), g * gm,
                                  narrow_side_m, narrow_open, ids,
                                  ids_origin, X0, Y0, g, pn)
        na, la = cv2.connectedComponents(cand.astype(np.uint8),
                                         connectivity=4)
        # общая граница куска с каждым фундаментом (пиксельные ребра)
        nlab = len(near) + 2
        cnt = np.zeros((na, nlab), np.int64)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            a = la[max(0, -dy):hh - max(0, dy), max(0, -dx):ww - max(0, dx)]
            b = lab[max(0, dy):hh - max(0, -dy), max(0, dx):ww - max(0, -dx)]
            m = (a > 0) & (b > 0)
            np.add.at(cnt, (a[m], b[m].astype(np.int64)), 1)
        side = cnt * (g * gm)
        hgt = np.array([0.0, float(pn.get("shift_m") or 0.0)] +
                       [float(t[2]["properties"].get("shift_m") or 0.0)
                        for t in near])
        ok = np.zeros(na, bool)
        for c in range(1, na):
            row = side[c]
            if (row >= min_side_m).sum() < 2 or row[1] < min_side_m:
                continue
            best = row.max()
            # владелец — самая длинная граница; при равенстве — ниже
            ties = np.nonzero(row >= best - 2 * g * gm)[0]
            owner = ties[np.argmin(hgt[ties])] if len(ties) > 1 else ties[0]
            ok[c] = owner == 1
        if not ok.any() and extra is None:
            continue
        sel = ok[la]
        area = np.bincount(la[sel], minlength=na) * (gm * g) ** 2
        dt = cv2.distanceTransform(cand.astype(np.uint8), cv2.DIST_L2, 3)
        wmax = np.zeros(na)
        np.maximum.at(wmax, la[sel], dt[sel])
        ok &= (2 * wmax * g * gm >= min_w_m) & (area >= min_area_m2)
        ok[0] = False
        sel = ok[la]
        if ok.any():
            b16 = _b16_win(flat, bld16, zx0, zy0, zx1, zy1, k // g, hh, ww)
            sh = np.bincount(la[sel], weights=b16[sel], minlength=na) / \
                np.maximum(np.bincount(la[sel], minlength=na), 1)
            ok &= sh >= min_z16
            # середина широкой щели (дальше core_m от фундаментов) — уже не
            # обводка между зданиями, а пиксели зума 16 целиком: проход между
            # домами в 2–3 м после размытия наполовину «здание» по краям, но
            # его середина — фон или смесь фона с обводкой
            core = sel & (dfp * g * gm > core_m)
            if core.any():
                r16 = _b16_win(flat, bld16, zx0, zy0, zx1, zy1, k // g, hh, ww,
                               blur=False)
                nc = np.bincount(la[core], minlength=na)
                sc = np.bincount(la[core], weights=r16[core], minlength=na) / \
                    np.maximum(nc, 1)
                ok &= (nc == 0) | (sc >= min_core16)
        if ids is not None and ok.any():
            ok &= _open_share(sel, la, na, ids, ids_origin, X0, Y0, g,
                              0.0) <= max_open
        ok[0] = False
        add = ok[la]
        if extra is not None:
            add |= extra
        if not add.any():
            continue
        res = _redraw_add(fn, own, add, busy, X0, Y0, g, gm, proj,
                          smooth_m, min_area_m2)
        if res is None:
            continue
        rings, area = res
        pn["_seam_ext"] = area
        info[ni][0], info[ni][1] = rings[0].min(0), rings[0].max(0)
        n_done += 1
    return n_done


def _adopt_neighbor_shift(footprints, groups, proj, gm, zoom,
                          min_edge_m=3.0, min_gain_m=1.0):
    """
    Часть дома у нижнего края (скругленный торец, секция) со стеной,
    срезанной рамкой (wall_min, стена дошла до края), чей пик на зуме 16
    закрыт цифрами номера дома, а примыкающая часть той же категории
    уже получила уверенный больший сдвиг (стена целиком или пик зума 16):
    это один дом, и крыша его поднята на одну высоту. Берется сдвиг
    соседа. Примыкание — общая кромка крыш не короче min_edge_m.
    """
    # пикселей вокруг кромки: крыши соседних частей разделены обводкой,
    # между контурами 2-4 px
    r = 6
    for fs in groups.values():
        for f in fs:
            pr = f["properties"]
            if (pr.get("shift_src") != "wall_min" or pr.get("_split")
                    or not (pr.get("_wall_edge", 0.0) >= 0.25
                            or pr.get("_cut_low"))):
                continue
            a = np.asarray(pr["_roof"], np.float64)
            amin, amax = a.min(0), a.max(0)
            best = None
            for g in fs:
                q = g["properties"]
                if (g is f or q.get("shift_src") not in ("wall", "z16")
                        or _skip_fp(q) or q.get("_split")
                        or (q["shift_px"] - pr["shift_px"]) * gm
                        < min_gain_m):
                    continue
                b = np.asarray(q["_roof"], np.float64)
                bmin, bmax = b.min(0), b.max(0)
                pad = (r + 1) * proj
                if (bmin[0] > amax[0] + pad or bmax[0] < amin[0] - pad
                        or bmin[1] > amax[1] + pad
                        or bmax[1] < amin[1] - pad):
                    continue
                # общая кромка по растру: пересечение крыш, раздутых на
                # r пикселей, — полоса шириной ~2r вдоль общей границы
                lo = np.minimum(amin, bmin)
                hi = np.maximum(amax, bmax)
                w = int((hi[0] - lo[0]) / proj) + 2 * r + 4
                h = int((hi[1] - lo[1]) / proj) + 2 * r + 4
                if w * h > 4e6:
                    continue

                def ras(ring):
                    m = np.zeros((h, w), np.uint8)
                    pts = np.column_stack(
                        ((ring[:, 0] - lo[0]) / proj + r + 2,
                         (hi[1] - ring[:, 1]) / proj + r + 2))
                    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
                    return cv2.dilate(m, np.ones((2 * r + 1, 2 * r + 1),
                                                 np.uint8))
                edge_m = (int((ras(a) & ras(b)).sum()) / (2.0 * r + 1)
                          * gm)
                if edge_m >= min_edge_m and (
                        best is None or q["shift_px"] > best["shift_px"]):
                    best = q
            if best is None:
                continue
            d = (best["shift_px"] - pr["shift_px"]) * proj
            f["geometry"]["coordinates"] = [
                [[x, y - d] for x, y in ring]
                for ring in f["geometry"]["coordinates"]]
            pr["shift_px"] = best["shift_px"]
            pr["shift_m"] = shift_to_ground_m(
                best["shift_px"], f["geometry"]["coordinates"][0], zoom)
            pr["shift_src"] = "z16"


def refine_footprints(footprints, flat, zoom, max_shift_m=60.0,
                      min_iou=0.6, cancel_cb=None, class_ranges=None,
                      ids=None, ids_origin=(0, 0)):
    """
    Дополняет фундаменты сравнением с плоской картой зума 16.

    Основной способ — высота стены под крышей (shift_src = "wall").
    Зум 16 используется в двух случаях:
    - стены не видно (shift_src = "none"): крыша опускается до лучшего
      совпадения с плоским зданием;
    - стена упирается в крышу другого здания впереди (shift_src =
      "wall_min"): видна только верхняя часть стены, настоящий сдвиг
      больше. Совпадение ищется не выше измеренной стены.
    Если совпадение уверенное, shift_src становится "z16".

    Цвета плоских зданий каждой категории берутся из фундаментов,
    найденных по стене, — поэтому способ работает и для своих категорий.
    class_ranges — {ключ категории: диапазоны цвета крыш}: по ним
    проверяются цвета плоских зданий на зуме 16.
    ids, ids_origin — маска номеров z21 и ее начало в глобальных
    пикселях (для _fill_occluded; None — без проверки по карте).
    Для всех зданий записывается flat_iou — насколько фундамент совпадает
    с плоской картой (1 — идеально), и flat_shift_m — сдвиг по зуму 16
    для сравнения.
    """
    if not footprints:
        return
    proj = 2 * ORIGIN_SHIFT / (TILE_SIZE * 2 ** zoom)      # м проекции / пиксель
    scale = flat.SUB / 2.0 ** (zoom - flat.zoom)           # пиксель -> ячейка
    groups = {}
    for f in footprints:
        pr = f["properties"]
        groups.setdefault(pr.get("key") or pr.get("type") or "", []).append(f)

    def roof_of(f):
        roof = f["properties"].get("_roof")
        if roof is not None:
            return roof
        sh = f["properties"]["shift_px"] * proj
        return [[x, y + sh] for x, y in f["geometry"]["coordinates"][0]]

    walls = [f["properties"]["shift_px"] for f in footprints
             if f["properties"].get("shift_src") in ("wall", "wall_min")]
    # предел поиска: чуть выше самого высокого здания с видимой стеной
    ring0 = footprints[0]["geometry"]["coordinates"][0]
    lat0 = merc_y_to_lat(sum(p[1] for p in ring0) / len(ring0))
    gm = ground_resolution(lat0, zoom)                       # м земли / пиксель
    limit_px = max_shift_m / gm
    if len(walls) >= 5:
        # редкие выбросы стены не расширяют поиск
        limit_px = min(limit_px, float(np.percentile(walls, 95)) * 1.4
                       + 6.0 / gm)
    good = [f for f in footprints if f["properties"].get("shift_src") == "wall"
            and not f["properties"].get("edge")]
    med_wall = (float(np.median([f["properties"]["shift_px"] for f in good]))
                if good else 0.0)

    # рамки всех фундаментов (м проекции) — чужие здания для
    # _flat_extend_top
    others = []
    for f in footprints:
        r = np.asarray(f["geometry"]["coordinates"][0], np.float64)
        others.append((r.min(0), r.max(0), f))

    pals = {}   # цвета зума 16 категорий с надежными зданиями
    for key, fs in groups.items():
        _tick(cancel_cb)
        calib = [f["geometry"]["coordinates"][0] for f in fs
                 if f["properties"].get("shift_src") == "wall"
                 and not f["properties"].get("edge")]
        trusted = len(calib) >= 3   # цвета зума 16 найдены по надежным зданиям
        if not calib:
            # в категории нет зданий с видимой стеной — берем крыши,
            # опущенные на типичный сдвиг по области
            calib = [[[x, y - med_wall * proj] for x, y in roof_of(f)]
                     for f in fs]
        pal = flat.palette(calib, near=(class_ranges or {}).get(key))
        if trusted:
            pals[key] = pal
        for j, f in enumerate(fs):
            _tick(cancel_cb, j, 50)
            pr = f["properties"]
            src = pr.get("shift_src")
            # предел поиска — в пикселях зума 16 (ячейки считает match)
            ious = flat.match(roof_of(f), pal,
                              limit_px / 2.0 ** (zoom - flat.zoom))
            if ious is None or not len(ious):
                continue
            cur = min(int(round(pr["shift_px"] * scale)), len(ious) - 1)
            free = _nearest_peak(ious, min_iou)
            if free is not None:
                pr["flat_shift_m"] = round(free / scale * gm, 2)
            best = None
            accept = min_iou
            if src == "none":
                best = free
                area_m2 = _ring_area(roof_of(f)) * (gm / proj) ** 2
                if (best is None and trusted and not pr.get("_cut")
                        and area_m2 < 300.0):
                    # Мелкое низкое здание (сарай, киоск, полоса гаражей):
                    # стена закрыта соседом или видна только сбоку, а пик
                    # на зуме 16 слабый — пиксель зума 16 (1.3 м) на малой
                    # площади размывает совпадение. Принимается только
                    # близкий пик (до 6 м — высота низкого здания; дальше
                    # чаще чужое здание или цифры номера дома), заметно
                    # лучший, чем крыша на месте. Самым маленьким (< 30 м²,
                    # единицы пикселей зума 16) порог чуть ниже, но и
                    # выигрыш нужен больше
                    small = area_m2 < 30.0
                    weak = _nearest_peak(ious, 0.40 if small else 0.45)
                    if (weak is not None and weak / scale * gm <= 6.0
                            and ious[weak] - ious[0]
                            >= (0.2 if small else 0.12)):
                        best = weak
                        accept = float(ious[weak])
                if (best is None and pr.get("_cut_low") and area_m2 < 60.0
                        and ious[0] < 0.2):
                    near = _nearest_peak(ious, 0.45)
                    if near is None or near / scale * gm > 6.0:
                        # Обрезок у нижнего края: низ крыши дома, который
                        # стоит за краем области. Его стена за краем, и
                        # фундамент, положенный на место крыши, лежит на
                        # земле перед домом на 15-25 м выше настоящего.
                        # Крыша остается (она так и нарисована), фундамент
                        # не выводится. Низкое здание у края (пик зума 16
                        # близко) не трогаем
                        pr["_drop_fp"] = True
            elif src == "wall_min" and not pr.get("_split"):
                # настоящий сдвиг не меньше видимой стены; заметно больше —
                # хотя бы на 1 м, иначе оставляем измерение по стене
                if ious[cur] >= 0.2:
                    best = _nearest_peak(ious, min_iou, start=cur, floor=0.2)
                else:
                    # при видимой стене совпадения нет совсем — сдвиг не
                    # «на холме» здания, а заметно ниже (стену закрыла
                    # крыша соседа или срезала рамка). Ограничение floor
                    # тут обрывало поиск на первом же шаге; ищем ближний
                    # пик ниже, но только очень уверенный
                    best = _nearest_peak(ious, max(min_iou, 0.65),
                                         start=cur)
                if best is not None and (best - cur) / scale * gm < 1.0:
                    best = None
            if best is not None and ious[best] >= accept:
                shift = best / scale
                d = (shift - pr["shift_px"]) * proj   # на сколько опустить
                f["geometry"]["coordinates"] = [
                    [[x, y - d] for x, y in r]
                    for r in f["geometry"]["coordinates"]]
                ring = f["geometry"]["coordinates"][0]
                pr["shift_px"] = round(shift, 1)
                pr["shift_m"] = shift_to_ground_m(shift, ring, zoom)
                pr["shift_src"] = "z16"
                cur = best
            pr["flat_iou"] = round(float(ious[cur]), 2)
            # Ни стены, ни плоского здания этого цвета на зуме 16 рядом —
            # скорее всего, это не здание, а площадь или двор, закрашенные
            # похожим цветом. Задача такие объекты не выводит
            if (trusted and src == "none" and not pr.get("edge")
                    and free is None and float(ious.max()) < 0.3):
                pr["_not_building"] = True
            if (trusted and src == "wall"
                    and not pr.get("_cut", pr.get("edge"))):
                _flat_extend_top(f, roof_of(f), flat, pal, others, zoom,
                                 gm)
    # торец дома у края, чья стена срезана рамкой, а пик зума 16 закрыт
    # цифрами номера, — на сдвиг примыкающей части того же дома
    _tick(cancel_cb)
    _adopt_neighbor_shift(footprints, groups, proj, gm, zoom)
    # части низких зданий под крышами высоких соседей — после того, как
    # все фундаменты получили окончательный сдвиг
    _tick(cancel_cb)
    _fill_occluded(footprints, flat, pals, zoom, gm, ids=ids,
                   ids_origin=ids_origin)
    # щели вдоль общей стены примыкающих зданий разной высоты, которые
    # _fill_occluded не закрыл (разница высот меньше 3 м, стена высокого
    # дома закрыта крышей низкого)
    _tick(cancel_cb)
    _close_adjacent(footprints, flat, pals, zoom, gm, ids=ids,
                    ids_origin=ids_origin)
    # щели вдоль крутых общих стен (уступы кромки крыши высокого дома)
    _tick(cancel_cb)
    _close_seams(footprints, flat, pals, zoom, gm, ids=ids,
                 ids_origin=ids_origin)


def drop_fp_thorns(f, max_deg=35.0, max_area_m2=1.0):
    """
    Убирает у фундамента тонкие шипы: вершину с углом меньше max_deg,
    если треугольник, который она отрезает, меньше max_area_m2.
    Такие шипы появляются, когда фундамент собирается из сдвинутой
    крыши и достроек (_fill_occluded и др.): крючок кромки крыши при
    другом сдвиге ложится на край достройки, и между ними остается
    игла в полметра. Контур крыши их не имеет (там шипы срезаются при
    сглаживании), а у фундамента это последний шаг. Кольцо, которое
    после удаления пересекает себя, остается как было. Порог 35°:
    настоящих углов зданий острее 35° с треугольником меньше 1 м2 нет
    (клиновидные дома — 22-25° при треугольнике 3-31 м2), а у 40° уже
    есть (39.6°, 0.93 м2).
    """
    if f["geometry"].get("type") != "Polygon":
        return 0
    coords = f["geometry"]["coordinates"]
    if not coords or not coords[0]:
        return 0
    lat = merc_y_to_lat(coords[0][0][1])
    k = math.cos(math.radians(lat))   # метры EPSG:3395 -> метры земли
    cos_max = math.cos(math.radians(max_deg))
    removed = 0
    out = []
    for ring in coords:
        pts = [np.asarray(p, np.float64) for p in ring[:-1]]
        changed = True
        while changed and len(pts) > 4:
            changed = False
            n = len(pts)
            for i in range(n):
                a = pts[i - 1] - pts[i]
                b = pts[(i + 1) % n] - pts[i]
                na, nb = np.hypot(*a), np.hypot(*b)
                if na * nb == 0 or np.dot(a, b) / (na * nb) <= cos_max:
                    continue
                tri = abs(a[0] * b[1] - a[1] * b[0]) / 2 * k * k
                if tri >= max_area_m2:
                    continue
                cand = pts[:i] + pts[i + 1:]
                if _ring_self_cross(np.array(cand)):
                    continue
                pts = cand
                removed += 1
                changed = True
                break
        c = [[float(x), float(y)] for x, y in pts]
        c.append(list(c[0]))
        out.append(c)
    if removed:
        f["geometry"]["coordinates"] = out
    return removed

def is_model_scrap(f, max_iou=0.05, max_shift_m=1.0, max_w_m=3.0):
    """
    Обрывок 3D-модели (храм, памятник): Яндекс рисует модель пестрой
    текстурой, и в маску категории попадает лишь узкий кусок ее цвета
    (апсида, край крыши). У такого куска нет ни стены (сдвиг меньше
    max_shift_m), ни здания на плоском зуме 16 (flat_iou меньше
    max_iou), и он узкий — короткая сторона описанного прямоугольника
    меньше max_w_m. Настоящая модель, распознанная целиком (башня, у
    которой фундамент лег на низ призмы), шире и со стеной. Без зума 16
    (flat_iou нет) — не трогается.
    """
    pr = f["properties"]
    iou = pr.get("flat_iou")
    if iou is None or iou >= max_iou or \
            float(pr.get("shift_m") or 0.0) >= max_shift_m:
        return False
    ring = f["geometry"]["coordinates"][0]
    k = math.cos(math.radians(merc_y_to_lat(ring[0][1])))
    pts = np.asarray(ring, np.float64)
    # от первой точки: координаты EPSG:3395 ~ 1e7, float32 их огрубил бы
    w, h = cv2.minAreaRect((pts - pts[0]).astype(np.float32))[1]
    return min(w, h) * k < max_w_m



# ----------------------------------------------------------------------
# Стены, уходящие за нижний край области
# ----------------------------------------------------------------------

EDGE_STRIP_M = 50.0     # глубина полосы под краем области, м
EDGE_STRIP_ROWS = 5     # и не больше стольких рядов тайлов


def edge_wall_candidates(footprints):
    """
    Здания, у которых стена (или и часть крыши) уходит за нижний край
    области: крыша срезана краем (сдвиг none) или стена дошла до края
    (wall_min, заметная доля столбцов срезана рамкой). Фундаменты из
    частей с разными сдвигами (_split) не трогаются.
    """
    out = []
    for f in footprints:
        pr = f["properties"]
        src = pr.get("shift_src")
        if pr.get("_split"):
            continue
        if ((src == "none" and pr.get("_cut_low"))
                or (src == "wall_min" and pr.get("_wall_edge", 0.0) >= 0.25)):
            out.append(f)
    return out


def _edge_wall_one(f, pts, ids, strip, cx0, cx1, sx0, loaded, em):
    """
    Высота стены одного здания по маске номеров области, продолженной
    полосой strip (уже загружено loaded строк). Возвращает (высота в
    пикселях, доля столбцов, закрытых чужой крышей, крыша продолжилась
    под краем заметно — это обрезок здания за краем), "more" — стена или
    срезанная крыша дошли до низа загруженной полосы, None — стены нет.
    """
    pr = f["properties"]
    H, W = ids.shape
    ry0 = max(0, int(math.floor(pts[:, 1].min())))
    if cx1 - cx0 < 2 or ry0 >= H:
        return None
    part = np.vstack((ids[ry0:H, cx0:cx1],
                      strip[:loaded, sx0:sx0 + (cx1 - cx0)]))
    roof = np.zeros(part.shape, np.uint8)
    poly = np.round(pts - (cx0, ry0)).astype(np.int32)
    cv2.fillPoly(roof, [poly], 1)
    own_area = int(roof.sum())
    if pr.get("_cut_low"):
        # крыша продолжается под краем: пиксели своей категории ниже
        # контура (контур сглаживанием отодвинут от края на em), связные
        # с ним; закрытие 3x3 — через линии обводки и разметки на крыше
        lo = max(0, H - ry0 - 2 * em - 4)
        cls = int(pr.get("_cls", 0))
        if cls > 0:
            roof[lo:] |= (part[lo:] == cls).view(np.uint8)
        roof = cv2.morphologyEx(roof, cv2.MORPH_CLOSE,
                                np.ones((3, 3), np.uint8))
        n, lab = cv2.connectedComponents(roof, connectivity=8)
        own = np.zeros((part.shape[0], part.shape[1]), np.uint8)
        cv2.fillPoly(own, [poly], 1)
        keep = np.unique(lab[own > 0])
        keep = keep[keep > 0]
        roof = np.isin(lab, keep).astype(np.uint8)
        del lab, own
        if roof[-1].any():
            return "more"       # крыша срезана и низом полосы
    cnts, _ = cv2.findContours(roof, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    h, occ, at_edge = wall_height_below(cnt, IdMask(part, WALL_ID),
                                        details="edge")
    if h <= 0:
        return None
    if at_edge >= 0.5:
        return "more"
    grown = int(roof.sum()) > 1.3 * max(own_area, 1)
    return h, max(0.0, occ - at_edge), grown


def measure_edge_walls(footprints, ids, origin, zoom, ranges, fetch_rows,
                       bbox_bottom=None, smooth_px=0, max_rows=None,
                       cancel_cb=None):
    """
    Стена здания у нижнего края области уходит за край: измеренный сдвиг
    занижен (wall_min) или не измерен вовсе (крыша срезана — none), а зум
    16 для срезанной крыши неоднозначен (у длинного дома совпадение
    одинаково в любом месте вдоль него). Под такими зданиями — и только в
    их столбцах — догружаются тайлы ниже края, по ряду за раз, пока стена
    не закончится (не глубже EDGE_STRIP_M и EDGE_STRIP_ROWS рядов), и
    стена мерится заново. Маска на всю ширину не строится: полоса —
    отдельная маленькая маска номеров только под кандидатами.

    ids, origin — маска номеров области и ее начало в глобальных
    пикселях. fetch_rows([(tx, ty), ...]) -> {(tx, ty): bytes или None}.
    Отсутствующий тайл не считается землей: стена «закончилась» бы на
    краю — такие здания остаются как есть (сдвиг найдет зум 16).
    Стена глубже полосы — тоже как есть. Крыши не меняются, только
    сдвиг и фундамент. bbox_bottom — нижний край рамки (глобальная y):
    фундамент, целиком лежащий ниже него, не выводится (_drop_fp).
    Возвращает число зданий с новым сдвигом.
    """
    cands = edge_wall_candidates(footprints)
    if not cands:
        return 0
    H, W = ids.shape
    X0, Y0 = origin
    proj = 2 * ORIGIN_SHIFT / (TILE_SIZE * 2 ** zoom)
    lat = merc_y_to_lat(ORIGIN_SHIFT - (Y0 + H) * proj)
    tile_m = ground_resolution(lat, zoom) * TILE_SIZE
    rows = max(1, min(max_rows or EDGE_STRIP_ROWS,
                      int(math.ceil(EDGE_STRIP_M / tile_m))))
    ty_below = (Y0 + H) // TILE_SIZE
    em = max(2, int(smooth_px))
    items = []
    for f in cands:
        r = np.asarray(f["properties"]["_roof"], np.float64)
        pts = np.column_stack(((r[:, 0] + ORIGIN_SHIFT) / proj - X0,
                               (ORIGIN_SHIFT - r[:, 1]) / proj - Y0))
        cx0 = max(0, int(math.floor(pts[:, 0].min())))
        cx1 = min(W, int(math.ceil(pts[:, 0].max())) + 1)
        if f["properties"].get("_cut_low"):
            # срезанная крыша под краем может уходить вбок (косой длинный
            # дом): ее низ и фасад — за столбцами видимой части. Полоса
            # шире на тайл с каждой стороны (в пределах области)
            cx0 = max(0, cx0 - TILE_SIZE)
            cx1 = min(W, cx1 + TILE_SIZE)
        a = (X0 + cx0) // TILE_SIZE
        b = (X0 + cx1 - 1) // TILE_SIZE
        items.append([a, b, f, pts, cx0, cx1])
    # группы по смежным столбцам тайлов: одна маленькая маска на группу
    items.sort(key=lambda it: it[0])
    groups = []
    for it in items:
        if groups and it[0] <= groups[-1][1] + 1:
            groups[-1][1] = max(groups[-1][1], it[1])
            groups[-1][2].append(it)
        else:
            groups.append([it[0], it[1], [it]])
    changed = 0
    for ga, gb, members in groups:
        _tick(cancel_cb)
        sb = MaskBuilder(ga, gb, ty_below, ty_below + rows - 1, ranges,
                         lut=False)
        pending = members
        for k in range(rows):
            need = sorted({tx for a, b, *_r in pending
                           for tx in range(a, b + 1)})
            got = fetch_rows([(tx, ty_below + k) for tx in need])
            ok = True
            for tx in need:
                data = (got or {}).get((tx, ty_below + k))
                if not data or not sb.add_tile(tx, ty_below + k, data):
                    ok = False
            if not ok:
                break           # нет тайла — не гадаем, оставляем как есть
            _tick(cancel_cb)
            loaded = (k + 1) * TILE_SIZE
            still = []
            for it in pending:
                a, b, f, pts, cx0, cx1 = it
                res = _edge_wall_one(f, pts, ids, sb.mask, cx0, cx1,
                                     X0 + cx0 - ga * TILE_SIZE, loaded, em)
                if res == "more":
                    still.append(it)
                elif res is not None:
                    changed += _apply_edge_wall(f, pts, res, proj, zoom,
                                                bbox_bottom, Y0)
            pending = still
            if not pending:
                break
        del sb
    return changed


def _apply_edge_wall(f, pts, res, proj, zoom, bbox_bottom, Y0):
    pr = f["properties"]
    h, occ, grown = res
    old = float(pr.get("shift_px") or 0.0)
    if pr.get("shift_src") == "wall_min" and h < old - 2:
        return 0        # полоса дала меньше видимой стены — не верим
    d = (h - old) * proj
    f["geometry"]["coordinates"] = [[[x, y - d] for x, y in r]
                                    for r in f["geometry"]["coordinates"]]
    pr["shift_px"] = h
    pr["shift_m"] = shift_to_ground_m(h, pr["_roof"], zoom)
    pr["shift_src"] = "wall_min" if occ >= 0.5 else "wall"
    if (grown and bbox_bottom is not None
            and pts[:, 1].min() + h > bbox_bottom - Y0):
        # обрезок крыши дома, стоящего за краем: его фундамент целиком
        # ниже рамки — не выводится (крыша остается, она так нарисована).
        # Целое здание у края с фундаментом чуть ниже рамки остается
        pr["_drop_fp"] = True
    return 1
