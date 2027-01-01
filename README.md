# Yandex Buildings Extractor (QGIS plugin)

![icon](yandex_buildings/icon.png)

**EN.** Extracts building footprints from Yandex Maps tiles. Draw an area on
the map, and the plugin downloads tiles, detects buildings by fill color and
vectorizes them. Yandex draws buildings in 3D with roofs raised by the
building height, so the main result is **footprints on the ground**: each roof
is lowered by the height of its visible wall (every building has its own
shift), with a fallback to the flat zoom-16 map where the wall is hidden.
Each building type (residential, non-residential, public, educational,
medical, cultural, or your own categories) is added as a separate layer in
EPSG:3395; an optional extra layer keeps the roofs as drawn on the map.

**RU.** Извлекает контуры зданий с карты Яндекса. Нарисуйте область на карте —
расширение скачает тайлы, выделит здания по цвету заливки и векторизует их.
Яндекс рисует здания в объеме, крыша поднята на высоту здания, поэтому
основной результат — **фундаменты, здания на земле**: каждая крыша опускается
на высоту видимой стены (у каждого здания свой сдвиг), а если стену не видно —
по плоской карте зума 16. Каждый тип зданий (жилые, нежилые, общественные,
учебные, медицинские, культурные или свои категории) добавляется отдельным
слоем в EPSG:3395; по желанию — еще слой крыш, как на карте.

## Features / Возможности

- Footprints on the ground with a per-building shift / фундаменты с
  индивидуальным сдвигом для каждого здания
- Optional roof layer as drawn on the map / слой крыш, как на карте (по желанию)
- Courtyards kept as holes / дворы сохраняются как дыры в полигонах
- Area selection by drawing a rectangle on the map / выбор области рамкой
- Zoom 19–21, filters in meters / зум 19–21, фильтры в метрах
- Custom categories with an eyedropper that reads the exact tile color /
  свои категории с пипеткой по точному цвету тайла
- Label and icon healing, right-angle squaring, fence filtering /
  заращивание подписей, спрямление углов, фильтр заборов
- Background task with progress and cancel / фоновая задача с отменой
- Russian and English interface / интерфейс на русском и английском

## Installation / Установка

From the QGIS plugin repository: *Plugins → Manage and Install Plugins*,
search for **Yandex Buildings Extractor**. Or download a release ZIP and use
*Install from ZIP*.

The plugin requires `opencv-python-headless`. It is installed automatically
by the [QPIP](https://plugins.qgis.org/plugins/a00_qpip/) plugin: QGIS offers
to install QPIP together with this plugin, and QPIP then offers to install
OpenCV. Manual alternative: open OSGeo4W Shell and run
`pip install opencv-python-headless`, then restart QGIS.

Модулю нужна библиотека `opencv-python-headless`. Ее автоматически ставит
модуль [QPIP](https://plugins.qgis.org/plugins/a00_qpip/): QGIS предложит
установить его вместе с этим модулем, а QPIP предложит поставить OpenCV.
Вручную: откройте OSGeo4W Shell, выполните `pip install opencv-python-headless`
и перезапустите QGIS.

Supports QGIS 3.18+ and QGIS 4 (Qt6) / Поддерживается QGIS 3.18+ и QGIS 4 (Qt6).

Detailed notes and version history (RU): [yandex_buildings/README.md](yandex_buildings/README.md).

## License

GNU GPL v2 or later — see [LICENSE](LICENSE).
