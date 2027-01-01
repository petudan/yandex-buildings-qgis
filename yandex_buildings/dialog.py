# -*- coding: utf-8 -*-
"""Диалог расширения. Интерфейс собран кодом, без .ui файла.

Все тексты берутся из i18n.tr() и обновляются в retranslate(),
поэтому язык переключается на лету, без перезапуска.
"""

import json
import os
import tempfile

from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QFormLayout, QLabel,
    QPushButton, QSpinBox, QDoubleSpinBox, QLineEdit, QProgressBar,
    QFileDialog, QDialogButtonBox, QMessageBox, QCheckBox, QInputDialog,
    QWidget, QScrollArea, QButtonGroup, QTabWidget, QFrame, QApplication,
    QStyle, QToolButton,
)
from qgis.core import QgsSettings

from .i18n import (tr, get_lang, set_lang, builtin_name, BUILTIN_KEYS,
                   LEGACY_NAMES)

SETTINGS_KEY = "yandex_buildings/classes_json"

_DEFAULT_RANGES = {
    "residential": ("230, 225, 220", "238, 233, 228"),
    "nonresidential": ("225, 225, 226; 233, 233, 233; 237, 237, 235",
                       "232, 232, 234; 234, 234, 236; 241, 241, 239"),
    "public": ("228, 218, 200", "240, 230, 218"),
    "educational": ("209, 206, 222", "219, 216, 232"),
    "medical": ("246, 217, 225", "255, 227, 235"),
    "cultural": ("242, 241, 234", "248, 247, 241"),
}


# Прежние стандартные диапазоны: если пользователь их не менял,
# при загрузке настроек они заменяются на текущие
_OLD_DEFAULT_RANGES = {
    "nonresidential": [("225, 225, 226", "233, 233, 234")],
}


def default_class_data():
    return [{"key": k, "name": "", "lo": _DEFAULT_RANGES[k][0],
             "hi": _DEFAULT_RANGES[k][1], "enabled": True}
            for k in BUILTIN_KEYS]


def display_name(d):
    """Название категории на текущем языке (свои — как ввел пользователь)."""
    key = d.get("key")
    return builtin_name(key) if key else d.get("name", "")


class WrapLabel(QLabel):
    """Подпись с переносом строк, которая сообщает раскладке свою
    настоящую высоту. Обычный QLabel с переносом при расчете
    минимального размера окна считается однострочным, из-за чего
    соседние виджеты налезали друг на друга."""

    def __init__(self, *a):
        super().__init__(*a)
        self.setWordWrap(True)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        h = self.heightForWidth(self.width())
        if h > 0 and h != self.minimumHeight():
            self.setMinimumHeight(h)

    def setText(self, text):
        super().setText(text)
        h = self.heightForWidth(max(self.width(), 1))
        if h > 0:
            self.setMinimumHeight(h)


class ExtractDialog(QDialog):
    """Окно параметров: область, категории, параметры, вывод."""

    pickColorRequested = pyqtSignal(int)  # индекс категории для пипетки
    languageChanged = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(580)
        self.bbox = None  # (lat_min, lat_max, lon_min, lon_max)

        root = QVBoxLayout(self)

        # --- Вкладки: «Основное» и «Параметры» ---
        # Высота окна не меняется при переключении, а нижняя панель
        # с кнопками всегда на месте.
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        # Привычный переключатель RU | ENG — в углу строки вкладок
        lang_box = QWidget()
        lang_row = QHBoxLayout(lang_box)
        lang_row.setContentsMargins(0, 0, 2, 0)
        lang_row.setSpacing(0)
        self.lang_group = QButtonGroup(self)
        self.lang_group.setExclusive(True)
        self.lang_buttons = {}
        for code, text in (("ru", "RU"), ("en", "ENG")):
            # компактная кнопка: высота подгоняется под строку вкладок
            # (в стиле QGIS она ниже обычной кнопки)
            b = QToolButton()
            b.setText(text)
            b.setCheckable(True)
            # ширина по тексту самой длинной надписи — «ENG» не обрезается
            b.setFixedWidth(b.fontMetrics().boundingRect("ENG").width() + 16)
            b.setChecked(get_lang() == code)
            b.clicked.connect(lambda _, c=code: self._set_language(c))
            self.lang_group.addButton(b)
            self.lang_buttons[code] = b
            lang_row.addWidget(b)
        self.tabs.setCornerWidget(lang_box, Qt.Corner.TopRightCorner)

        main_page = QWidget()
        layout = QVBoxLayout(main_page)
        params_page = QWidget()
        params_layout = QVBoxLayout(params_page)
        self.tabs.addTab(self._scrollable(main_page), "")
        self.tabs.addTab(self._scrollable(params_page), "")
        self._pages = (main_page, params_page)
        self._fitted = False

        # --- Область ---
        self.area_group = QGroupBox()
        area_layout = QVBoxLayout(self.area_group)
        self.extent_label = QLabel()
        self.extent_label.setWordWrap(True)
        self.draw_button = QPushButton()
        self.hide_rect_button = QPushButton()
        btn_row = QHBoxLayout()
        btn_row.addWidget(self.draw_button)
        btn_row.addWidget(self.hide_rect_button)
        area_layout.addWidget(self.extent_label)
        area_layout.addLayout(btn_row)
        layout.addWidget(self.area_group)

        # --- Типы зданий ---
        self.cls_group = QGroupBox()
        cls_v = QVBoxLayout(self.cls_group)
        self.classes_hint = WrapLabel()
        cls_v.addWidget(self.classes_hint)
        self.rows_widget = QWidget()
        self.rows_layout = QVBoxLayout(self.rows_widget)
        self.rows_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        self.rows_scroll = scroll
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.rows_widget)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumHeight(120)
        cls_v.addWidget(scroll, 1)

        cls_btns = QHBoxLayout()
        self.add_btn = QPushButton()
        self.add_btn.clicked.connect(self.add_category)
        self.reset_btn = QPushButton()
        self.reset_btn.clicked.connect(self.reset_categories)
        cls_btns.addWidget(self.add_btn)
        cls_btns.addWidget(self.reset_btn)
        cls_btns.addStretch()
        cls_v.addLayout(cls_btns)
        layout.addWidget(self.cls_group, 1)

        self.classes_data = self._load_classes_data()
        self.class_rows = []

        # --- Результат ---
        self.out_group = QGroupBox()
        out_v = QVBoxLayout(self.out_group)
        out_layout = QHBoxLayout()
        self.out_edit = QLineEdit()
        browse = QPushButton("...")
        browse.setFixedWidth(32)
        browse.clicked.connect(self._browse)
        out_layout.addWidget(self.out_edit)
        out_layout.addWidget(browse)
        out_v.addLayout(out_layout)
        # основной результат — фундаменты; крыши в объеме — побочный слой
        self.roofs_check = QCheckBox()
        self.roofs_check.setChecked(True)
        out_v.addWidget(self.roofs_check)
        layout.addWidget(self.out_group)

        # --- Вкладка «Параметры»: загрузка ---
        self.download_group = QGroupBox()
        dform = QFormLayout(self.download_group)

        self.zoom_label = QLabel()
        self.zoom_spin = QSpinBox()
        self.zoom_spin.setRange(19, 21)
        self.zoom_spin.setValue(21)
        dform.addRow(self.zoom_label, self.zoom_spin)

        self.tiles_limit_label = QLabel()
        self.tiles_limit_spin = QSpinBox()
        self.tiles_limit_spin.setRange(100, 200000)
        self.tiles_limit_spin.setSingleStep(500)
        self.tiles_limit_spin.setValue(4000)
        dform.addRow(self.tiles_limit_label, self.tiles_limit_spin)

        self.workers_label = QLabel()
        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(1, 32)
        self.workers_spin.setValue(12)
        dform.addRow(self.workers_label, self.workers_spin)
        params_layout.addWidget(self.download_group)

        # --- Вкладка «Параметры»: обработка ---
        self.processing_group = QGroupBox()
        form = QFormLayout(self.processing_group)

        self.min_area_label = QLabel()
        self.min_area_spin = QSpinBox()
        self.min_area_spin.setRange(0, 100000)
        self.min_area_spin.setValue(10)
        form.addRow(self.min_area_label, self.min_area_spin)

        self.min_width_label = QLabel()
        self.min_width_spin = QDoubleSpinBox()
        self.min_width_spin.setRange(0.0, 50.0)
        self.min_width_spin.setSingleStep(0.5)
        self.min_width_spin.setValue(1.5)
        form.addRow(self.min_width_label, self.min_width_spin)

        self.edge_label = QLabel()
        self.edge_spin = QDoubleSpinBox()
        self.edge_spin.setRange(0.0, 5.0)
        self.edge_spin.setSingleStep(0.5)
        self.edge_spin.setValue(1.5)
        form.addRow(self.edge_label, self.edge_spin)

        self.label_radius_label = QLabel()
        self.label_radius_spin = QSpinBox()
        self.label_radius_spin.setRange(0, 30)
        self.label_radius_spin.setValue(10)
        form.addRow(self.label_radius_label, self.label_radius_spin)

        self.offset_label = QLabel()
        self.offset_x_spin = QSpinBox()
        self.offset_x_spin.setRange(-30, 30)
        self.offset_y_spin = QSpinBox()
        self.offset_y_spin.setRange(-30, 30)
        self.right_label = QLabel()
        self.down_label = QLabel()
        off_row = QHBoxLayout()
        off_row.addWidget(self.right_label)
        off_row.addWidget(self.offset_x_spin)
        off_row.addWidget(self.down_label)
        off_row.addWidget(self.offset_y_spin)
        form.addRow(self.offset_label, off_row)

        self.rect_check = QCheckBox()
        self.rect_check.setChecked(True)
        form.addRow("", self.rect_check)

        params_layout.addWidget(self.processing_group)
        params_layout.addStretch()

        # --- Нижняя панель: всегда видна ---
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        root.addWidget(self.progress)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        self.buttons = QDialogButtonBox()
        self.run_button = self.buttons.addButton(
            "Run", QDialogButtonBox.ButtonRole.AcceptRole)
        self.cancel_button = self.buttons.addButton(
            "Cancel", QDialogButtonBox.ButtonRole.ActionRole)
        self.cancel_button.setEnabled(False)
        self.close_button = self.buttons.addButton(
            "Close", QDialogButtonBox.ButtonRole.RejectRole)
        self.buttons.rejected.connect(self.close)
        root.addWidget(self.buttons)

        # не выше доступной области экрана: на маленьких мониторах
        # прокручивается содержимое вкладки, а не уезжают кнопки
        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setMaximumHeight(screen.availableGeometry().height() - 40)

        self.retranslate()

    # ------------------------------------------------------------------
    # Язык
    # ------------------------------------------------------------------

    def showEvent(self, event):
        super().showEvent(event)
        if not self._fitted:
            self._fitted = True
            self._fit_to_content()
        self._fit_lang_buttons()

    def _fit_lang_buttons(self):
        """Кнопки RU | ENG не выше строки вкладок — иначе обрезаются."""
        h = self.tabs.tabBar().height() or self.tabs.tabBar().sizeHint().height()
        h = max(16, h - 4)
        for b in self.lang_buttons.values():
            b.setFixedHeight(h)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_lang_buttons()

    def _fit_to_content(self):
        """Подбирает высоту окна по более высокой вкладке, чтобы при
        открытии ничего не прокручивалось (если хватает экрана)."""
        page_h = max(p.sizeHint().height() for p in self._pages)
        bar_h = self.tabs.tabBar().sizeHint().height()
        bottom_h = (self.progress.sizeHint().height()
                    + self.status_label.sizeHint().height()
                    + self.buttons.sizeHint().height())
        m = self.layout().contentsMargins()
        need = page_h + bar_h + bottom_h + m.top() + m.bottom() + 40
        # ширина: содержимое вкладки плюс полоса прокрутки, чтобы поля
        # справа не срезались, когда содержимое прокручивается
        page_w = max(p.minimumSizeHint().width() for p in self._pages)
        sb = self.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
        need_w = page_w + sb + m.left() + m.right() + 16
        self.setMinimumWidth(max(580, need_w))
        self.resize(max(self.width(), need_w),
                    min(need, self.maximumHeight()))

    @staticmethod
    def _scrollable(page):
        """Страница вкладки в прокручиваемой области без рамки."""
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(page)
        return area

    def _set_language(self, lang):
        b = self.lang_buttons.get(lang)
        if b is not None and not b.isChecked():
            b.setChecked(True)   # язык сменили не кликом — синхронизируем
        if lang == get_lang():
            return
        set_lang(lang)
        self.retranslate()
        self.languageChanged.emit(lang)

    def retranslate(self):
        """Обновляет все тексты интерфейса на текущем языке."""
        self.setWindowTitle(tr("window_title"))
        for b in self.lang_buttons.values():
            b.setToolTip(tr("tip_language"))

        self.area_group.setTitle(tr("grp_area"))
        self._update_extent_label()
        self.draw_button.setText(tr("btn_draw"))
        self.hide_rect_button.setText(tr("btn_hide_rect"))

        self.cls_group.setTitle(tr("grp_classes"))
        self.classes_hint.setText(tr("classes_hint"))
        self.add_btn.setText(tr("btn_add_cat"))
        self.reset_btn.setText(tr("btn_reset_cat"))
        if self.class_rows:
            self._sync_rows_to_data()
        self._rebuild_rows()

        self.tabs.setTabText(0, tr("tab_main"))
        self.tabs.setTabText(1, tr("tab_params"))
        self.download_group.setTitle(tr("grp_download"))
        self.processing_group.setTitle(tr("grp_processing"))
        self.zoom_label.setText(tr("lbl_zoom"))
        self.zoom_spin.setToolTip(tr("tip_zoom"))
        self.tiles_limit_label.setText(tr("lbl_tiles_limit"))
        self.tiles_limit_spin.setToolTip(tr("tip_tiles_limit"))
        self.workers_label.setText(tr("lbl_workers"))
        self.workers_spin.setToolTip(tr("tip_workers"))
        self.min_area_label.setText(tr("lbl_min_area"))
        self.min_area_spin.setToolTip(tr("tip_min_area"))
        self.min_width_label.setText(tr("lbl_min_width"))
        self.min_width_spin.setToolTip(tr("tip_min_width"))
        self.offset_label.setText(tr("lbl_offset"))
        self.right_label.setText(tr("lbl_right"))
        self.down_label.setText(tr("lbl_down"))
        self.offset_x_spin.setToolTip(tr("tip_offset"))
        self.offset_y_spin.setToolTip(tr("tip_offset"))
        self.edge_label.setText(tr("lbl_edge"))
        self.edge_spin.setToolTip(tr("tip_edge"))
        self.label_radius_label.setText(tr("lbl_label_radius"))
        self.label_radius_spin.setToolTip(tr("tip_label_radius"))
        self.rect_check.setText(tr("chk_rect"))
        self.roofs_check.setText(tr("chk_roofs"))
        self.roofs_check.setToolTip(tr("tip_roofs"))
        self.rect_check.setToolTip(tr("tip_rect"))

        self.out_group.setTitle(tr("grp_output"))
        self.out_edit.setPlaceholderText(tr("out_placeholder"))

        self.run_button.setText(tr("btn_run"))
        self.cancel_button.setText(tr("btn_cancel"))
        self.cancel_button.setToolTip(tr("tip_cancel"))
        self.close_button.setText(tr("btn_close"))

    def _update_extent_label(self):
        if self.bbox is None:
            self.extent_label.setText(tr("area_not_set"))
        else:
            lat0, lat1, lon0, lon1 = self.bbox
            self.extent_label.setText(tr("area_coords", lat0=lat0, lat1=lat1,
                                         lon0=lon0, lon1=lon1))

    # ------------------------------------------------------------------
    # Категории: загрузка, сохранение, строки интерфейса
    # ------------------------------------------------------------------

    @staticmethod
    def _load_classes_data():
        raw = QgsSettings().value(SETTINGS_KEY, "")
        if raw:
            try:
                data = json.loads(raw)
                if isinstance(data, list) and data:
                    # миграция с версий до 1.17: стандартные категории
                    # хранились русским названием, без ключа
                    for d in data:
                        if "key" not in d:
                            key = LEGACY_NAMES.get(d.get("name", ""))
                            d["key"] = key
                            if key:
                                d["name"] = ""
                        # обновление неизмененных стандартных диапазонов
                        key = d.get("key")
                        old = (d.get("lo", "").strip(), d.get("hi", "").strip())
                        if key in _OLD_DEFAULT_RANGES and old in \
                                _OLD_DEFAULT_RANGES[key]:
                            d["lo"], d["hi"] = _DEFAULT_RANGES[key]
                    return data
            except (ValueError, TypeError, AttributeError):
                pass
        return default_class_data()

    def save_classes(self):
        self._sync_rows_to_data()
        QgsSettings().setValue(SETTINGS_KEY, json.dumps(self.classes_data))

    def _sync_rows_to_data(self):
        for i, (name, check, lo_edit, hi_edit) in enumerate(self.class_rows):
            if i >= len(self.classes_data):
                break
            self.classes_data[i]["enabled"] = check.isChecked()
            self.classes_data[i]["lo"] = lo_edit.text()
            self.classes_data[i]["hi"] = hi_edit.text()

    def _rebuild_rows(self):
        while self.rows_layout.count():
            item = self.rows_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                # сразу убираем с экрана: deleteLater удаляет отложенно,
                # и старые строки успевали нарисоваться поверх новых
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.class_rows = []
        for idx, d in enumerate(self.classes_data):
            name = display_name(d)
            roww = QWidget()
            row = QHBoxLayout(roww)
            row.setContentsMargins(0, 0, 0, 0)
            check = QCheckBox(name)
            check.setChecked(bool(d.get("enabled", True)))
            check.setMinimumWidth(165)
            lo_edit = QLineEdit(d.get("lo", ""))
            hi_edit = QLineEdit(d.get("hi", ""))
            # поле не уже текста «255, 255, 255»
            min_w = lo_edit.fontMetrics().boundingRect(
                "255, 255, 255").width() + 18
            for e in (lo_edit, hi_edit):
                e.setMinimumWidth(min_w)
            for e in (lo_edit, hi_edit):
                e.editingFinished.connect(self.save_classes)
            check.toggled.connect(self.save_classes)
            pick = QPushButton("⊕")
            pick.setFixedWidth(28)
            pick.setToolTip(tr("tip_pick"))
            pick.clicked.connect(
                lambda _, i=idx: self.pickColorRequested.emit(i))
            rm = QPushButton("✕")
            rm.setFixedWidth(28)
            rm.setToolTip(tr("tip_delete"))
            rm.clicked.connect(lambda _, i=idx: self.delete_category(i))
            row.addWidget(check)
            row.addWidget(lo_edit)
            row.addWidget(QLabel("—"))
            row.addWidget(hi_edit)
            row.addWidget(pick)
            row.addWidget(rm)
            self.rows_layout.addWidget(roww)
            self.class_rows.append((name, check, lo_edit, hi_edit))
        # прижимаем строки кверху, чтобы они не растягивались по высоте
        self.rows_layout.addStretch()
        # список прокручивается по вертикали, поэтому сам сообщает
        # раскладке нужную ширину строк — иначе кнопки справа срезались
        sb = self.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
        self.rows_scroll.setMinimumWidth(
            self.rows_widget.minimumSizeHint().width() + sb + 4)

    def add_category(self):
        name, ok = QInputDialog.getText(self, tr("dlg_new_cat_title"),
                                        tr("dlg_new_cat_label"))
        name = (name or "").strip()
        if not ok or not name:
            return
        if any(display_name(d) == name for d in self.classes_data):
            QMessageBox.warning(self, tr("dlg_cat_exists_title"),
                                tr("dlg_cat_exists", name=name))
            return
        self._sync_rows_to_data()
        self.classes_data.append(
            {"key": None, "name": name, "lo": "", "hi": "", "enabled": True})
        self._rebuild_rows()
        self.save_classes()

    def delete_category(self, idx):
        name = display_name(self.classes_data[idx])
        res = QMessageBox.question(
            self, tr("dlg_del_title"), tr("dlg_del", name=name),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if res != QMessageBox.StandardButton.Yes:
            return
        self._sync_rows_to_data()
        del self.classes_data[idx]
        self._rebuild_rows()
        self.save_classes()

    def reset_categories(self):
        res = QMessageBox.question(
            self, tr("dlg_reset_title"), tr("dlg_reset"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if res != QMessageBox.StandardButton.Yes:
            return
        self.classes_data = default_class_data()
        self._rebuild_rows()
        self.save_classes()

    def apply_picked_color(self, idx, rgb, tol=5):
        """Добавляет цвет с пипетки диапазоном +-tol в категорию idx."""
        if not 0 <= idx < len(self.class_rows):
            return
        name, check, lo_edit, hi_edit = self.class_rows[idx]
        lo = ", ".join(str(max(0, v - tol)) for v in rgb)
        hi = ", ".join(str(min(255, v + tol)) for v in rgb)
        lo_t, hi_t = lo_edit.text().strip(), hi_edit.text().strip()
        lo_edit.setText(f"{lo_t}; {lo}" if lo_t else lo)
        hi_edit.setText(f"{hi_t}; {hi}" if hi_t else hi)
        check.setChecked(True)
        self.save_classes()
        self.status_label.setText(tr("picked_status", r=rgb[0], g=rgb[1],
                                     b=rgb[2], name=name))

    def closeEvent(self, event):
        self.save_classes()
        super().closeEvent(event)

    # ------------------------------------------------------------------

    def _browse(self):
        path, _ = QFileDialog.getSaveFileName(
            self, tr("dlg_save_geojson"), "buildings_yandex.geojson",
            "GeoJSON (*.geojson)")
        if path:
            self.out_edit.setText(path)

    def set_bbox(self, lat_min, lat_max, lon_min, lon_max):
        self.bbox = (lat_min, lat_max, lon_min, lon_max)
        self._update_extent_label()

    def get_output_path(self):
        path = self.out_edit.text().strip()
        if not path:
            fd, path = tempfile.mkstemp(
                suffix=".geojson", prefix="buildings_yandex_")
            os.close(fd)
            self.out_edit.setText(path)
        return path

    @staticmethod
    def _parse_rgb(text):
        vals = tuple(int(v) for v in text.split(","))
        if len(vals) != 3 or any(not 0 <= v <= 255 for v in vals):
            raise ValueError(text)
        return vals

    def get_classes(self):
        """
        Возвращает список включенных классов
        [{"name", "key", "ranges": [(lower, upper), ...]}] или None.
        name — название на текущем языке, key — ключ стандартной
        категории (None для пользовательских).
        """
        self.save_classes()
        classes = []
        for i, (name, check, lo_edit, hi_edit) in enumerate(self.class_rows):
            if not check.isChecked():
                continue
            lo_parts = [p for p in
                        (s.strip() for s in lo_edit.text().split(";")) if p]
            hi_parts = [p for p in
                        (s.strip() for s in hi_edit.text().split(";")) if p]
            if not lo_parts and not hi_parts:
                QMessageBox.warning(self, tr("err_empty_cat_title"),
                                    tr("err_empty_cat", name=name))
                return None
            try:
                if not lo_parts or len(lo_parts) != len(hi_parts):
                    raise ValueError
                ranges = [(self._parse_rgb(lo), self._parse_rgb(hi))
                          for lo, hi in zip(lo_parts, hi_parts)]
            except ValueError:
                QMessageBox.warning(self, tr("err_title"),
                                    tr("err_rgb", name=name))
                return None
            classes.append({"name": name,
                            "key": self.classes_data[i].get("key"),
                            "ranges": ranges})
        if not classes:
            QMessageBox.warning(self, tr("err_no_classes_title"),
                                tr("err_no_classes"))
            return None
        return classes

    def set_running(self, running):
        self.run_button.setEnabled(not running)
        self.draw_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        if running:
            self.progress.setValue(0)
