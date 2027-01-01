# -*- coding: utf-8 -*-
"""
Фоновая задача QGIS: параллельная загрузка тайлов и обработка.
Выполняется в отдельном потоке, интерфейс QGIS не замирает,
задачу можно отменить из панели задач.
"""

import http.client
import json
import ssl
import threading
import time
import traceback
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from qgis.core import QgsTask

from . import core
from .i18n import tr

# Хост задан жестко: запросы уходят только по HTTPS на сервер тайлов
# Яндекса, подменить схему или адрес извне невозможно.
TILE_HOST = "core-renderer-tiles.maps.yandex.net"
TILE_PATH = "/tiles?l=map&x={x}&y={y}&z={z}&scale=1&lang=ru_RU"

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/124.0 Safari/537.36"),
    "Referer": "https://yandex.ru/maps/",
}

DEFAULT_WORKERS = 12  # параллельных загрузок по умолчанию
RETRIES = 3

# Защищенный контекст: проверка сертификата и имени хоста включены
_SSL_CTX = ssl.create_default_context()
# Одно HTTPS-соединение на поток: keep-alive ускоряет загрузку
_local = threading.local()


def _proxy_for_tiles():
    """
    Системный прокси для HTTPS (переменные окружения или настройки
    Windows), как это делал urllib. Возвращает (host, port) или None.
    Только чтение настроек: сам urllib.request.urlopen не используется.
    """
    try:
        if urllib.request.proxy_bypass(TILE_HOST):
            return None
        proxy = urllib.request.getproxies().get("https")
    except Exception:
        return None
    if not proxy:
        return None
    parsed = urllib.parse.urlsplit(proxy if "://" in proxy
                                   else "http://" + proxy)
    if not parsed.hostname:
        return None
    return parsed.hostname, parsed.port or 8080


_PROXY = _proxy_for_tiles()


def _get_conn():
    conn = getattr(_local, "conn", None)
    if conn is None:
        if _PROXY:
            # HTTPS через прокси: туннель CONNECT до сервера тайлов,
            # сертификат Яндекса проверяется как обычно
            conn = http.client.HTTPSConnection(_PROXY[0], _PROXY[1],
                                               timeout=20, context=_SSL_CTX)
            conn.set_tunnel(TILE_HOST, 443)
        else:
            conn = http.client.HTTPSConnection(TILE_HOST, timeout=20,
                                               context=_SSL_CTX)
        _local.conn = conn
        _local.fresh = True
    return conn


def _drop_conn():
    conn = getattr(_local, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except OSError:
            pass
        _local.conn = None


def _fetch_tile(tx, ty, zoom, stop=None):
    """Скачивает один тайл с повторами. Возвращает bytes или None.
    stop — threading.Event: если установлен (отмена), новые попытки
    не начинаются."""
    path = TILE_PATH.format(x=int(tx), y=int(ty), z=int(zoom))
    attempt = 0
    while attempt < RETRIES:
        if stop is not None and stop.is_set():
            return None
        conn = _get_conn()
        reused = not getattr(_local, "fresh", True)
        _local.fresh = False
        try:
            conn.request("GET", path, headers=HEADERS)
            resp = conn.getresponse()
            data = resp.read()
            if resp.will_close:
                _drop_conn()  # сервер закрывает соединение — не ждем ошибки
            if resp.status == 200 and data:
                return data
        except (OSError, http.client.HTTPException):
            _drop_conn()
            if reused:
                # сервер закрыл простаивавшее соединение — это не сбой:
                # сразу повторяем на новом, без паузы и без траты попытки
                continue
        attempt += 1
        if attempt < RETRIES:
            time.sleep(0.25 * attempt)
    return None


class ExtractBuildingsTask(QgsTask):
    """Загрузка тайлов -> маска -> полигоны -> GeoJSON."""

    def __init__(self, bbox4326, zoom, classes, min_area,
                 max_tiles=4000, label_radius=10, rect_threshold=0.82,
                 simplify=0.015, min_width=8, offset=(0.0, 0.0),
                 eps_cap=8.0, slit_px=0.0, workers=DEFAULT_WORKERS,
                 edge_px=1.5, roofs_path=None, terrace_px=0.0,
                 smooth_px=0):
        """
        classes — список словарей:
        {"name": str, "ranges": [((r,g,b), (r,g,b)), ...], "out_path": str}
        В out_path пишутся фундаменты категории (основной результат:
        здания на земле). roofs_path — общий файл крыш всех категорий
        в том виде, как их рисует Яндекс (поднятыми в объеме);
        None — крыши не сохраняются.
        min_area и min_width здесь уже в пикселях (пересчет из метров
        делает вызывающая сторона).
        """
        super().__init__(tr("task_title"), QgsTask.Flag.CanCancel)
        self.bbox = bbox4326          # (lat_min, lat_max, lon_min, lon_max)
        self.zoom = zoom
        self.classes = classes
        self.min_area = min_area
        self.max_tiles = max_tiles
        self.label_radius = label_radius
        self.rect_threshold = rect_threshold
        self.simplify = simplify
        self.min_width = min_width
        self.offset = offset
        self.eps_cap = eps_cap
        self.slit_px = slit_px
        self.edge_px = edge_px
        self.workers = max(1, int(workers))
        # путь к файлу крыш (None — слой крыш не нужен)
        self.roofs_path = roofs_path
        self.terrace_px = terrace_px
        self.smooth_px = smooth_px
        self.n_roofs = 0
        self.n_edge = 0      # зданий со стеной, измеренной ниже края

        self.error = None
        self.n_features = {}          # имя класса -> число зданий
        self.n_tiles = 0
        self.n_failed = 0

    def run(self):
        try:
            return self._run()
        except core.Cancelled:
            return False  # пользователь нажал «Отменить»
        except Exception:
            self.error = traceback.format_exc()
            return False

    def _run(self):
        lat_min, lat_max, lon_min, lon_max = self.bbox
        tx_min, tx_max, ty_min, ty_max = core.tile_range(
            lat_min, lat_max, lon_min, lon_max, self.zoom)

        coords = [(tx, ty)
                  for tx in range(tx_min, tx_max + 1)
                  for ty in range(ty_min, ty_max + 1)]
        self.n_tiles = len(coords)

        if self.n_tiles > self.max_tiles:
            self.error = tr("err_too_many", n=self.n_tiles,
                            limit=self.max_tiles)
            return False

        ranges = [c["ranges"] for c in self.classes]
        builder = core.MaskBuilder(tx_min, tx_max, ty_min, ty_max, ranges)

        # Загрузка параллельно; маска заполняется сразу, RGB не копится.
        # Отмена проверяется 5 раз в секунду, даже если сеть подвисла;
        # при отмене пул не ждет уже идущих запросов.
        done = 0
        stop = threading.Event()
        pool = ThreadPoolExecutor(max_workers=self.workers)
        try:
            futures = {pool.submit(_fetch_tile, tx, ty, self.zoom, stop):
                       (tx, ty) for tx, ty in coords}
            pending = set(futures)
            while pending:
                if self.isCanceled():
                    return False
                finished, pending = wait(pending, timeout=0.2,
                                         return_when=FIRST_COMPLETED)
                for fut in finished:
                    tx, ty = futures[fut]
                    data = fut.result()
                    if data is None or not builder.add_tile(tx, ty, data):
                        self.n_failed += 1
                    done += 1
                self.setProgress(done / self.n_tiles * 80.0)
        finally:
            stop.set()
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except TypeError:  # Python < 3.9
                for f in futures:
                    f.cancel()
                pool.shutdown(wait=False)

        if self.isCanceled():
            return False

        if self.n_failed >= self.n_tiles:
            self.error = tr("err_no_tiles", zoom=self.zoom)
            return False
        self.setProgress(82.0)
        # полупрозрачные части крыш высоких зданий, попавшие по цвету в
        # другую категорию, — обратно своей крыше (см. absorb_faded_roofs)
        if self.terrace_px > 0:
            builder.absorb_faded_roofs(self.terrace_px, self.min_width)

        n = len(self.classes)
        all_footprints = []           # фундаменты всех категорий
        all_roofs = []                # крыши всех категорий
        # подписи/иконки/ореолы и стены (стены нейтральны при лечении):
        # считаются на лету из маски номеров, отдельно не хранятся
        label = builder.label_view()
        wall = builder.wall_view()
        ground = builder.ground_view()
        for i, cls in enumerate(self.classes, start=1):
            if self.isCanceled():
                return False
            base = 82.0 + (i - 1) / n * 16.0

            def progress(frac, base=base):
                self.setProgress(base + frac * 16.0 / n)

            binary = builder.class_mask(i, terrace_px=self.terrace_px,
                                        terrace_min_w=self.min_width)
            geojson = core.process_mask(binary, tx_min, ty_min,
                                        self.zoom, self.min_area,
                                        self.label_radius,
                                        self.rect_threshold, self.simplify,
                                        self.min_width, self.offset,
                                        allowed=label, eps_cap=self.eps_cap,
                                        slit_px=self.slit_px,
                                        edge_px=self.edge_px,
                                        wall=wall,
                                        cancel_cb=self.isCanceled,
                                        progress_cb=progress,
                                        footprints=True,
                                        smooth_px=self.smooth_px,
                                        ground=ground)
            del binary
            for f in geojson["features"]:
                f["properties"]["type"] = cls["name"]
                all_roofs.append(f)
            for f in geojson.pop("footprints", []):
                f["properties"]["type"] = cls["name"]
                f["properties"]["key"] = cls.get("key") or ""
                f["properties"]["_cls"] = i
                all_footprints.append(f)
        if self.isCanceled():
            return False

        # стены, уходящие за нижний край области, — по тайлам ниже края
        # (только в столбцах под такими зданиями)
        self._measure_edge_walls(all_footprints, builder, ranges)
        if self.isCanceled():
            return False

        # сдвиги, которые не удалось измерить по стене, — по зуму 16
        self.setProgress(98.0)
        self._refine_by_flat_zoom(all_footprints, builder.mask,
                                  (tx_min * core.TILE_SIZE,
                                   ty_min * core.TILE_SIZE))
        if self.isCanceled():
            return False

        # основной результат: фундаменты, по файлу на категорию
        # «здания» без стены, которых нет и на плоской карте зума 16
        # (площади, дворы похожего цвета), — не выводим ни фундамент,
        # ни крышу
        drop = {(f["properties"]["type"], f["properties"]["id"])
                for f in all_footprints
                if f["properties"].pop("_not_building", False)}
        # обрезки крыш у нижнего края, чей фундамент за краем области:
        # крыша выводится, фундамент — нет
        all_footprints = [f for f in all_footprints
                          if not f["properties"].pop("_drop_fp", False)]
        # обрывки 3D-моделей (узкий кусок без стены и без здания на
        # зуме 16): фундамент не выводится, крыша остается
        all_footprints = [f for f in all_footprints
                          if not core.is_model_scrap(f)]
        if drop:
            all_footprints = [f for f in all_footprints
                              if (f["properties"]["type"],
                                  f["properties"]["id"]) not in drop]
            all_roofs = [f for f in all_roofs
                         if (f["properties"]["type"],
                             f["properties"]["id"]) not in drop]
        by_cls = {}
        for f in all_footprints:
            # служебные поля core.py в слой не пишутся
            f["properties"].pop("_roof", None)
            f["properties"].pop("_flat_ext", None)
            f["properties"].pop("_cut", None)
            f["properties"].pop("_cut_low", None)
            f["properties"].pop("_wall_edge", None)
            f["properties"].pop("_occ_ext", None)
            f["properties"].pop("_split", None)
            f["properties"].pop("_adj_ext", None)
            f["properties"].pop("_seam_ext", None)
            # тонкие шипы, оставшиеся после достроек
            core.drop_fp_thorns(f)
            by_cls.setdefault(f["properties"].pop("_cls"), []).append(f)
        for i, cls in enumerate(self.classes, start=1):
            feats = by_cls.get(i, [])
            self.n_features[cls["name"]] = len(feats)
            with open(cls["out_path"], "w", encoding="utf-8") as fh:
                json.dump(core.build_geojson(feats), fh, ensure_ascii=False)

        # побочный слой: крыши, как их рисует Яндекс
        if self.roofs_path:
            for k, f in enumerate(all_roofs, start=1):
                f["properties"]["id"] = k
            self.n_roofs = len(all_roofs)
            with open(self.roofs_path, "w", encoding="utf-8") as fh:
                json.dump(core.build_geojson(all_roofs), fh,
                          ensure_ascii=False)
        self.setProgress(100.0)
        # отмена, нажатая во время последней категории
        return not self.isCanceled()

    def _measure_edge_walls(self, footprints, builder, ranges):
        """
        Догрузка тайлов под нижним краем области — только в столбцах под
        зданиями, чья стена уходит за край (см. core.measure_edge_walls).
        Ошибка загрузки — фундаменты остаются как есть.
        """
        if not footprints:
            return

        def fetch_rows(coords):
            if not coords or self.isCanceled():
                return {}
            stop = threading.Event()
            with ThreadPoolExecutor(
                    max_workers=min(self.workers, len(coords))) as pool:
                futs = {pool.submit(_fetch_tile, tx, ty, self.zoom, stop):
                        (tx, ty) for tx, ty in coords}
                return {futs[f]: f.result() for f in futs}

        lat_min, _, lon_min, _ = self.bbox
        bottom = core.latlon_to_global_pixels(lat_min, lon_min,
                                              self.zoom)[1]
        self.n_edge = core.measure_edge_walls(
            footprints, builder.mask,
            (builder.tx_min * core.TILE_SIZE,
             builder.ty_min * core.TILE_SIZE),
            self.zoom, ranges, fetch_rows, bbox_bottom=bottom,
            smooth_px=self.smooth_px, cancel_cb=self.isCanceled)

    def _refine_by_flat_zoom(self, footprints, ids=None, origin=(0, 0)):
        """
        Фундаменты зданий, у которых стену не видно, достраиваются по
        плоской карте зума 16 (там здания без псевдообъема). Нужно всего
        несколько тайлов; при ошибке загрузки фундаменты остаются как есть.
        """
        if not footprints or self.zoom <= core.FLAT_ZOOM:
            return
        z = core.FLAT_ZOOM
        lat_min, lat_max, lon_min, lon_max = self.bbox
        tx0, tx1, ty0, ty1 = core.tile_range(lat_min, lat_max,
                                             lon_min, lon_max, z)
        ty1 += 1  # фундамент лежит ниже крыши — запас на ряд тайлов вниз
        flat = core.FlatReference(tx0, tx1, ty0, ty1, z)
        stop = threading.Event()
        ok = 0
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futs = {pool.submit(_fetch_tile, x, y, z, stop): (x, y)
                    for x in range(tx0, tx1 + 1)
                    for y in range(ty0, ty1 + 1)}
            for fut, (x, y) in futs.items():
                if self.isCanceled():
                    stop.set()
                    return
                ok += flat.add_tile(x, y, fut.result())
        if ok:
            ranges = {(c.get("key") or c["name"]): c["ranges"]
                      for c in self.classes}
            core.refine_footprints(footprints, flat, self.zoom,
                                   cancel_cb=self.isCanceled,
                                   class_ranges=ranges, ids=ids,
                                   ids_origin=origin)
