"""Interactive tree inventory, point-cloud canvas and full parameter inspector."""
from pathlib import Path
import numpy as np

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton,
    QScrollArea, QSizePolicy, QSlider, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from PointCloud.forest_rtk import (
    CRS_PRESETS, CRS_SOURCE_TEXT, convert_point_to_lonlat, format_lonlat,
    parse_control_point_file, parse_crs_input,
)
from PointCloud.forest_viewer import ForestCanvas
from Toolbox.task_support import bind_task
from Toolbox.soft_widgets import SoftComboBox, SoftScrollArea


RTK_FIELDS = [
    ("Longitude_deg", "RTK 经度", "lon"),
    ("Latitude_deg", "RTK 纬度", "lat"),
    ("X", "RTK 投影 X", "m"),
    ("Y", "RTK 投影 Y", "m"),
    ("Z_Base_m", "树基绝对高程 Z", "m"),
    ("Z_Top_m", "树顶绝对高程 Z", "m"),
    ("GPS_Time_s", "GPS 时间", "s"),
    ("RTK_CRS", "坐标系 (CRS)", "text"),
    ("RTK_CRS_Source", "CRS 来源", "text"),
]

FIELDS = [
    ("高度与点数", [("Height_m", "树高 · P99", "m"), ("HeightMax_m", "最高点高度", "m"),
      ("NPoints", "完整实例点数", "点")]),
    ("树干与胸径", [("DBH_cm", "胸径", "cm"), ("DBH_status", "胸径状态", ""),
      ("DBH_points", "胸径切片点数", "点"), ("DBH_fit_inlier", "拟合内点率", "%"),
      ("DBH_fit_rmse_m", "拟合误差 RMSE", "m"), ("DBH_arc_deg", "圆弧覆盖", "°"),
      ("StemVolume_m3", "估算材积", "m³")]),
    ("树冠结构", [("ClearBole_m", "几何枝下高", "m"), ("CrownBase_m", "几何冠基部", "m"),
      ("CrownLength_m", "冠长", "m"), ("CrownRatio", "冠长率", "%"),
      ("CrownEW_m", "X 方向冠幅", "m"), ("CrownNS_m", "Y 方向冠幅", "m"),
      ("CrownDiameter_m", "平均冠幅", "m"), ("CrownArea_m2", "冠投影面积", "m²"),
      ("CrownVolume_m3", "树冠体积", "m³"), ("CrownSliceCoverage", "有效切片比例", "%")]),
    ("地面支持", [("GroundSupportedFraction", "地面支持比例", "%"),
      ("GroundDistanceP95_m", "地面支持距离 P95", "m")]),
]


class SceneTask(QThread):
    status_signal = pyqtSignal(object)
    finished_signal = pyqtSignal(object, str)

    def __init__(self, function, *args):
        super().__init__()
        self.function, self.args = function, args

    def stop(self):
        self.requestInterruption()

    def run(self):
        try:
            result = self.function(*self.args, cancelled=self.isInterruptionRequested, notify=self.status_signal.emit)
            self.finished_signal.emit(result, "")
        except Exception as exc:
            self.finished_signal.emit(None, str(exc))


class NumericItem(QTableWidgetItem):
    def __lt__(self, other):
        return self.data(Qt.UserRole) < other.data(Qt.UserRole)


class ForestWorkspace(QWidget):
    busy_changed = pyqtSignal(bool)
    status_changed = pyqtSignal(str)
    loaded = pyqtSignal(object)

    def __init__(self, host, quality_text):
        super().__init__(host)
        self.host, self.quality_text = host, quality_text
        self.scene = None
        self.rows = {}
        self.selected_id = 0
        self.last_export = None
        self._detail_cache = {}
        self._detail_requested_id = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        self.summary = QLabel("点云与参数联动 · 选择一棵树，查看完整属性")
        self.summary.setObjectName("summaryLabel")
        layout.addWidget(self.summary)
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        layout.addWidget(split, 1)

        # Left/Main pane: 3D canvas on top, wide multi-column parameter & RTK inspector on bottom.
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 6, 0)
        center_layout.setSpacing(6)
        vertical = QSplitter(Qt.Vertical)
        vertical.setChildrenCollapsible(False)

        canvas_panel = QWidget()
        canvas_layout = QVBoxLayout(canvas_panel)
        canvas_layout.setContentsMargins(0, 0, 0, 4)
        canvas_layout.setSpacing(6)
        tools = QHBoxLayout()
        tools.setSpacing(5)
        self.color = SoftComboBox()
        self.color.setMinimumWidth(116)
        for label, data in (("实例颜色", "instance"), ("离地高度", "height"), ("原始 RGB", "rgb")):
            self.color.addItem(label, data)
        self.color.setToolTip("切换颜色只影响显示，不修改点云或标签")
        tools.addWidget(self.color)
        for label, direction in (("三维", "iso"), ("俯视", "top"), ("正视", "front")):
            button = QPushButton(label)
            button.setObjectName("secondaryButton")
            button.setStyleSheet("padding: 5px 8px; min-width: 0px;")
            button.clicked.connect(lambda _, d=direction: self.canvas.reset_view(d))
            tools.addWidget(button)
        fit = QPushButton("适应视图")
        fit.setObjectName("secondaryButton")
        fit.setStyleSheet("padding: 5px 8px; min-width: 0px;")
        fit.clicked.connect(lambda: self.canvas.reset_view())
        tools.addWidget(fit)
        tools.addStretch()
        snapshot = QPushButton("保存视图")
        snapshot.setObjectName("secondaryButton")
        snapshot.setStyleSheet("padding: 5px 8px; min-width: 0px;")
        snapshot.clicked.connect(self._snapshot)
        tools.addWidget(snapshot)
        canvas_layout.addLayout(tools)
        options = QHBoxLayout()
        options.setSpacing(6)
        self.ground = QCheckBox("背景点")
        self.ground.setChecked(True)
        self.labels = QCheckBox("树木编号")
        self.labels.setChecked(True)
        self.normalized = QCheckBox("离地高度视图")
        self.edl = QCheckBox("EDL 立体光照")
        self.edl.setChecked(True)
        self.edl.setToolTip("Eye-Dome Lighting 屏幕空间深度光照，增强树干与树冠立体层次感")
        for control in (self.ground, self.labels, self.normalized, self.edl):
            options.addWidget(control)
        options.addStretch()
        options.addWidget(QLabel("点大小"))
        self.point_size = QSlider(Qt.Horizontal)
        self.point_size.setRange(1, 3)
        self.point_size.setValue(2)
        self.point_size.setMinimumWidth(48)
        self.point_size.setMaximumWidth(80)
        options.addWidget(self.point_size)
        canvas_layout.addLayout(options)
        self.canvas = ForestCanvas()
        self.canvas.setMinimumHeight(220)
        canvas_layout.addWidget(self.canvas, 1)
        vertical.addWidget(canvas_panel)

        # Bottom wide inspector: full tree parameters & RTK cards visible side-by-side without horizontal scrolling.
        details = SoftScrollArea()
        details.setObjectName("inspector")
        details.setWidgetResizable(True)
        details.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        details.setMinimumHeight(240)
        details.setFrameShape(QFrame.NoFrame)
        self.detail_content = QWidget()
        self.detail_content.setObjectName("inspectorBody")
        bottom = QVBoxLayout(self.detail_content)
        bottom.setContentsMargins(12, 8, 12, 10)
        bottom.setSpacing(6)

        header_row = QHBoxLayout()
        header_row.setSpacing(8)
        self.tree_title = QLabel("选择一棵树")
        self.tree_title.setObjectName("pageTitle")
        self.tree_title.setStyleSheet("font-size: 15px; font-weight: 700;")
        self.tree_subtitle = QLabel("点击点云或右侧实例列表")
        self.tree_subtitle.setWordWrap(True)
        self.tree_subtitle.setObjectName("summaryLabel")
        self.quality = QLabel("尚未选择实例")
        self.quality.setWordWrap(True)
        self.quality.setObjectName("qualityNote")
        self.quality.setStyleSheet("padding: 4px 8px;")
        header_row.addWidget(self.tree_title)
        header_row.addWidget(self.tree_subtitle, 1)
        header_row.addWidget(self.quality)
        bottom.addLayout(header_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self.isolate_button = QPushButton("独立查看")
        self.overview_button = QPushButton("回到全景")
        self.overview_button.setObjectName("secondaryButton")
        self.isolate_button.clicked.connect(self.show_instance)
        self.overview_button.clicked.connect(self.show_overview)
        self.export_button = QPushButton("导出单木")
        self.export_button.setToolTip("导出当前选中单木的完整原始精度 LAZ")
        self.export_button.clicked.connect(lambda: self._choose_export(False))
        self.export_all_button = QPushButton("导出全部")
        self.export_all_button.setObjectName("secondaryButton")
        self.export_all_button.setToolTip("导出全部单木 LAZ 与参数表")
        self.export_all_button.clicked.connect(lambda: self._choose_export(True))
        self.export_model_button = QPushButton("模型数据集")
        self.export_model_button.setObjectName("secondaryButton")
        self.export_model_button.setToolTip("将该结果（含 ReviewRequired 质检标记）送入 03 模块，转为 PTv3 / ForestFormer3D / Mask3D 等训练数据集")
        self.export_model_button.clicked.connect(self._send_to_model_export)
        for btn in (self.isolate_button, self.overview_button, self.export_button,
                    self.export_all_button, self.export_model_button):
            btn.setStyleSheet("padding: 4px 10px;")
            btn.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
            action_row.addWidget(btn)
        action_row.addStretch()
        bottom.addLayout(action_row)

        self.detail_labels = {}
        self._active_crs = ""
        self._active_crs_name = ""
        self._active_crs_source = "unknown"

        self._cards_grid = QGridLayout()
        self._cards_grid.setHorizontalSpacing(10)
        self._cards_grid.setVerticalSpacing(10)

        # Card 0: RTK location card (wide enough for full coordinates & CRS controls).
        self._rtk_card = QGroupBox("RTK 定位信息")
        self._rtk_card.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        rtk_layout = QVBoxLayout(self._rtk_card)
        rtk_layout.setContentsMargins(10, 8, 10, 8)
        rtk_layout.setSpacing(5)
        self.rtk_crs_combo = SoftComboBox()
        self.rtk_crs_combo.setEditable(True)
        self.rtk_crs_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.rtk_crs_combo.setMinimumContentsLength(8)
        self.rtk_crs_combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.rtk_crs_combo.view().setMinimumWidth(360)
        for code, title in CRS_PRESETS:
            self.rtk_crs_combo.addItem(title, code)
        self.rtk_crs_combo.setCurrentIndex(0)
        self.rtk_crs_combo.lineEdit().setPlaceholderText("选择或输入 EPSG:4509 等")
        self.rtk_crs_combo.setToolTip("若点云文件头未写入 CRS，请在此选择坐标系（如 GoSLAM 北京选 EPSG:4509）以换算经纬度；选择后自动记住")
        rtk_layout.addWidget(self.rtk_crs_combo)
        rtk_buttons = QHBoxLayout()
        rtk_buttons.setSpacing(6)
        self.rtk_cp_button = QPushButton("导入控制点")
        self.rtk_cp_button.setObjectName("secondaryButton")
        self.rtk_cp_button.setToolTip("导入 GoSLAM ControlPoint.txt 自动校验并设置 RTK 坐标系")
        self.rtk_cp_button.setStyleSheet("padding: 4px 6px;")
        self.rtk_cp_button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.rtk_cp_button.clicked.connect(self._import_control_point)
        self.copy_rtk_button = QPushButton("复制 RTK")
        self.copy_rtk_button.setObjectName("secondaryButton")
        self.copy_rtk_button.setToolTip("复制当前单木的经纬度、投影 XYZ 与绝对高程")
        self.copy_rtk_button.setStyleSheet("padding: 4px 6px;")
        self.copy_rtk_button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.copy_rtk_button.clicked.connect(self._copy_rtk)
        rtk_buttons.addWidget(self.rtk_cp_button, 1)
        rtk_buttons.addWidget(self.copy_rtk_button, 1)
        rtk_layout.addLayout(rtk_buttons)
        rtk_form = QFormLayout()
        rtk_form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        rtk_form.setHorizontalSpacing(8)
        rtk_form.setVerticalSpacing(3)
        for name, label, unit in RTK_FIELDS:
            value = QLabel("—")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            value.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            value.setWordWrap(True)
            value.setMinimumWidth(0)
            value.setToolTip(name)
            rtk_form.addRow(label, value)
            self.detail_labels[name] = value
        rtk_layout.addLayout(rtk_form)
        rtk_layout.addStretch()

        # Card 1: Core KPI tiles + Height/Points + Stem/DBH.
        self._stem_card = QWidget()
        self._stem_card.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        col1_layout = QVBoxLayout(self._stem_card)
        col1_layout.setContentsMargins(0, 0, 0, 0)
        col1_layout.setSpacing(8)
        highlights = QHBoxLayout()
        highlights.setSpacing(6)
        self.highlights = {}
        for name, title in (("Height_m", "树高 / m"), ("DBH_cm", "胸径 / cm"), ("CrownDiameter_m", "冠幅 / m")):
            tile = QFrame()
            tile.setObjectName("metricTile")
            tile.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            tile_layout = QVBoxLayout(tile)
            tile_layout.setContentsMargins(6, 6, 6, 6)
            tile_layout.setSpacing(2)
            value = QLabel("—")
            value.setObjectName("metricValue")
            value.setStyleSheet("font-size: 13pt;")
            label = QLabel(title)
            label.setObjectName("summaryLabel")
            tile_layout.addWidget(value)
            tile_layout.addWidget(label)
            highlights.addWidget(tile, 1)
            self.highlights[name] = value
        col1_layout.addLayout(highlights)

        # Card 2: Crown structure + Ground support + method note.
        self._crown_card = QWidget()
        self._crown_card.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        col2_layout = QVBoxLayout(self._crown_card)
        col2_layout.setContentsMargins(0, 0, 0, 0)
        col2_layout.setSpacing(8)

        for idx, (title, fields) in enumerate(FIELDS):
            group = QGroupBox(title)
            form = QFormLayout(group)
            form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
            form.setContentsMargins(10, 8, 10, 8)
            form.setHorizontalSpacing(8)
            form.setVerticalSpacing(3)
            for name, label, unit in fields:
                value = QLabel("—")
                value.setTextInteractionFlags(Qt.TextSelectableByMouse)
                value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                value.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
                value.setWordWrap(True)
                value.setMinimumWidth(0)
                value.setToolTip(name)
                form.addRow(label, value)
                self.detail_labels[name] = value
            if idx < 2:
                col1_layout.addWidget(group)
            else:
                col2_layout.addWidget(group)

        col1_layout.addStretch()
        self.method_label = QLabel("树高使用 P99；冠幅使用 2%–98% 分位宽度。预览经过抽样，实例导出保留完整点与原属性。")
        self.method_label.setWordWrap(True)
        self.method_label.setObjectName("summaryLabel")
        col2_layout.addWidget(self.method_label)
        col2_layout.addStretch()

        self._card_columns = 0
        self._details_scroll = details
        bottom.addLayout(self._cards_grid)
        details.setWidget(self.detail_content)
        self._reflow_inspector_cards(960)
        vertical.addWidget(details)
        vertical.setSizes([380, 430])
        vertical.setStretchFactor(0, 4)
        vertical.setStretchFactor(1, 5)
        center_layout.addWidget(vertical, 1)
        split.addWidget(center)

        # Right pane: full-height instance table for fast browsing without squeezing rows.
        listing = QWidget()
        listing.setMinimumWidth(370)
        list_layout = QVBoxLayout(listing)
        list_layout.setContentsMargins(6, 0, 0, 0)
        list_layout.setSpacing(6)
        list_header = QHBoxLayout()
        list_title = QLabel("单木实例列表")
        list_title.setStyleSheet("font-size: 14px; font-weight: 600;")
        self.review_only = QCheckBox("仅看质量提示")
        list_header.addWidget(list_title)
        list_header.addStretch()
        list_header.addWidget(self.review_only)
        list_layout.addLayout(list_header)
        self.search = QLineEdit()
        self.search.setPlaceholderText("查找单木编号…")
        list_layout.addWidget(self.search)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["编号", "树高", "胸径", "冠幅", "点数", "状态"])
        for col, tip in enumerate(("单木编号", "树高 P99 (m)", "胸径 (cm)", "平均冠幅 (m)", "完整实例点数", "质检状态")):
            self.table.horizontalHeaderItem(col).setToolTip(tip)
        self.table.setStyleSheet(
            "QHeaderView::section { padding: 5px 4px; }"
            "QTableWidget::item { padding: 2px 4px; }"
        )
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(28)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        header.setMinimumSectionSize(46)
        self.table.setVerticalScrollMode(QTableWidget.ScrollPerPixel)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        list_layout.addWidget(self.table, 1)
        split.addWidget(listing)
        split.setSizes([960, 420])
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        self.color.currentIndexChanged.connect(self._display_options)
        self.ground.toggled.connect(self._display_options)
        self.labels.toggled.connect(self._display_options)
        self.edl.toggled.connect(self._display_options)
        self.point_size.valueChanged.connect(self._display_options)
        self.normalized.toggled.connect(self._height_view)
        self.search.textChanged.connect(self._filter)
        self.review_only.toggled.connect(self._filter)
        self.rtk_crs_combo.currentIndexChanged.connect(self._on_rtk_crs_changed)
        self.rtk_crs_combo.lineEdit().editingFinished.connect(self._on_rtk_crs_changed)
        self.canvas.tree_selected.connect(self.select_tree)
        self.canvas.isolation_requested.connect(self.show_instance)
        self.table.itemSelectionChanged.connect(self._table_selected)
        split.splitterMoved.connect(lambda *_: self._reflow_inspector_cards(self._details_scroll.viewport().width()))
        self.clear()

    def _reflow_inspector_cards(self, available_width):
        cols = 3 if available_width >= 820 else (2 if available_width >= 520 else 1)
        if cols == self._card_columns:
            return
        self._card_columns = cols
        cards = (self._rtk_card, self._stem_card, self._crown_card)
        for card in cards:
            self._cards_grid.removeWidget(card)
        for c in range(3):
            self._cards_grid.setColumnStretch(c, 1 if c < cols else 0)
        if cols == 3:
            self._cards_grid.addWidget(self._rtk_card, 0, 0)
            self._cards_grid.addWidget(self._stem_card, 0, 1)
            self._cards_grid.addWidget(self._crown_card, 0, 2)
        elif cols == 2:
            self._cards_grid.addWidget(self._rtk_card, 0, 0)
            self._cards_grid.addWidget(self._stem_card, 0, 1)
            self._cards_grid.addWidget(self._crown_card, 1, 0, 1, 2)
        else:
            for r, card in enumerate(cards):
                self._cards_grid.addWidget(card, r, 0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reflow_inspector_cards(self._details_scroll.viewport().width())

    def clear(self):
        self.scene = None
        self.rows = {}
        self.selected_id = 0
        self._detail_cache = {}
        self._detail_requested_id = None
        self._active_crs = ""
        self._active_crs_name = ""
        self._active_crs_source = "unknown"
        self.rtk_crs_combo.blockSignals(True)
        self.rtk_crs_combo.setCurrentIndex(0)
        self.rtk_crs_combo.blockSignals(False)
        self.table.setRowCount(0)
        self.search.clear()
        self.review_only.setChecked(False)
        self.canvas.set_scene(None)
        self.tree_title.setText("选择一棵树")
        self.tree_subtitle.setText("点击点云或右侧实例列表")
        self.quality.setText("尚未选择实例")
        self.summary.setText("点云与参数联动 · 选择一棵树，查看完整属性与 RTK 信息")
        for label in self.detail_labels.values():
            label.setText("—")
        for label in self.highlights.values():
            label.setText("—")
        self._set_actions(False)

    def _set_actions(self, enabled):
        self.export_button.setEnabled(enabled and bool(self.selected_id))
        self.isolate_button.setEnabled(enabled and bool(self.selected_id))
        self.export_all_button.setEnabled(enabled and bool(self.scene))
        self.export_model_button.setEnabled(enabled and bool(self.scene))
        self.copy_rtk_button.setEnabled(enabled and bool(self.selected_id))
        self.rtk_cp_button.setEnabled(enabled and bool(self.scene))
        self.rtk_crs_combo.setEnabled(enabled and bool(self.scene))

    def _send_to_model_export(self):
        if self.scene and self.host.scene_worker is None and getattr(self.host, "worker", None) is None:
            self.host.continue_requested.emit("forest-training", {"output_directory": self.scene["root"]})

    def _task(self, function, args, callback):
        if self.host.scene_worker is not None:
            return False
        self.host.scene_worker = SceneTask(function, *args)
        self.host.scene_worker.status_signal.connect(lambda data: self.status_changed.emit(
            f"{'准备点云预览' if data.get('stage') == 'scene' else '导出完整实例'}：{data.get('points', 0):,} / {data.get('total', 0):,}"))
        bind_task(self.host, "scene_worker", callback)
        self._set_actions(False)
        self.busy_changed.emit(True)
        self.host.scene_worker.start()
        return True

    def load(self, directory):
        from PointCloud.forest_scene import load_scene
        if self.host.scene_worker is not None:
            return
        self.clear()
        self.status_changed.emit("正在加载实例点云预览与参数…")
        self._task(load_scene, (directory,), self._loaded)

    def _update_summary_banner(self):
        if not self.scene:
            return
        crs_tag = f"  ·  RTK {self._active_crs}" if self._active_crs else "  ·  RTK 未指定坐标系（可在下方选择）"
        self.summary.setText(
            f"{len(self.rows):,} 个实例  ·  完整点云 {self.scene['manifest']['point_count']:,} 点  ·  "
            f"预览抽样 {len(self.scene['ids']):,} 点{crs_tag}"
        )

    def _sync_crs_combo(self, code):
        self.rtk_crs_combo.blockSignals(True)
        if not code:
            self.rtk_crs_combo.setCurrentIndex(0)
        else:
            idx = self.rtk_crs_combo.findData(code)
            if idx >= 0:
                self.rtk_crs_combo.setCurrentIndex(idx)
            else:
                self.rtk_crs_combo.setEditText(code)
        if self.rtk_crs_combo.lineEdit() is not None:
            self.rtk_crs_combo.lineEdit().setCursorPosition(0)
        self.rtk_crs_combo.blockSignals(False)

    def _remember_fallback_crs(self, code):
        settings = getattr(self.host, "settings", None)
        if settings is not None:
            settings.setValue("metrics/fallback_crs", str(code or "").strip())

    def _set_active_crs(self, code, name="", source="user_specified"):
        self._active_crs = str(code or "").strip()
        self._active_crs_name = str(name or "").strip()
        self._active_crs_source = source if self._active_crs else "unknown"
        self._sync_crs_combo(self._active_crs)
        self._update_summary_banner()
        if self.selected_id:
            self._update_rtk_panel(self.selected_id)

    def set_rtk_crs(self, crs_text, remember=True):
        """Programmatic / UI entry point to switch the active RTK CRS."""
        raw = str(crs_text or "").strip()
        if not raw:
            if remember:
                self._remember_fallback_crs("")
            rtk = (self.scene or {}).get("rtk") or {}
            self._set_active_crs(rtk.get("crs", ""), rtk.get("crs_name", ""), rtk.get("crs_source", "unknown"))
            return
        crs = parse_crs_input(raw)
        epsg = crs.to_epsg()
        code = f"EPSG:{epsg}" if epsg else crs.to_string()
        if remember:
            self._remember_fallback_crs(code)
        self._set_active_crs(code, "", "user_specified")

    def _on_rtk_crs_changed(self, *_):
        if not self.scene:
            return
        idx = self.rtk_crs_combo.currentIndex()
        text = self.rtk_crs_combo.currentText().strip()
        if idx >= 0 and self.rtk_crs_combo.itemText(idx) == text:
            code = str(self.rtk_crs_combo.itemData(idx) or "")
        else:
            code = text
        try:
            self.set_rtk_crs(code, remember=True)
        except ValueError as exc:
            QMessageBox.warning(self, "坐标系格式无效", str(exc))
            self._sync_crs_combo(self._active_crs)

    def _import_control_point(self):
        if not self.scene:
            return
        start = self.scene.get("root", "")
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 GoSLAM ControlPoint.txt", start, "文本文件 (*.txt);;所有文件 (*)",
        )
        if not path:
            return
        parsed = parse_control_point_file(path)
        if not parsed:
            QMessageBox.warning(self, "ControlPoint.txt 解析失败", "未在文件中识别到有效的投影坐标与 GPS 控制点。")
            return
        self._remember_fallback_crs(parsed["crs"])
        self._set_active_crs(parsed["crs"], parsed.get("crs_name", ""), "control_point_txt")
        self.status_changed.emit(f"已从 ControlPoint.txt 校验识别 RTK 坐标系：{parsed['crs']}（误差 {parsed['control_point_error_m']:.4f} m）")

    def _tree_rtk_values(self, tree_id):
        row = self.rows[tree_id]
        x = float(row["X"]) if row.get("X") not in ("", None) else None
        y = float(row["Y"]) if row.get("Y") not in ("", None) else None
        z_base = float(row["Z_Base_m"]) if row.get("Z_Base_m") not in ("", None) else None
        z_top = float(row["Z_Top_m"]) if row.get("Z_Top_m") not in ("", None) else None
        if (z_base is None or z_top is None) and self.scene is not None:
            mask = self.scene["ids"] == tree_id
            if mask.any():
                origin_z = float(self.scene["origin"][2])
                z_pts = np.asarray(self.scene["xyz"][mask, 2], dtype="f8") + origin_z
                if z_top is None:
                    z_top = float(z_pts.max())
                if z_base is None:
                    h_pts = np.asarray(self.scene["height"][mask], dtype="f8")
                    valid = np.isfinite(h_pts)
                    if valid.any():
                        z_base = float(np.median(z_pts[valid] - h_pts[valid]))
        gps_time = float(row["GPS_Time_s"]) if row.get("GPS_Time_s") not in ("", None) else None
        crs_code = self._active_crs or str(row.get("RTK_CRS") or "")
        lon = lat = None
        geo_status = "no_crs"
        row_crs = str(row.get("RTK_CRS") or "")
        if crs_code and crs_code == row_crs and row.get("Longitude_deg") not in ("", None) and row.get("Latitude_deg") not in ("", None):
            lon = float(row["Longitude_deg"])
            lat = float(row["Latitude_deg"])
            geo_status = "ok"
        elif crs_code and x is not None and y is not None:
            geo_status, lon, lat = convert_point_to_lonlat(x, y, crs_code)
        elif x is None or y is None:
            geo_status = "missing_xy"
        return dict(x=x, y=y, z_base=z_base, z_top=z_top, lon=lon, lat=lat, geo_status=geo_status,
                    gps_time=gps_time, crs=crs_code, crs_name=self._active_crs_name,
                    crs_source=self._active_crs_source if crs_code else "unknown")

    def _update_rtk_panel(self, tree_id):
        row = self.rows[tree_id]
        info = self._tree_rtk_values(tree_id)
        if info["geo_status"] == "ok":
            lon_hemi = "E" if info["lon"] >= 0 else "W"
            lat_hemi = "N" if info["lat"] >= 0 else "S"
            self.detail_labels["Longitude_deg"].setText(f"{abs(info['lon']):.6f}° {lon_hemi}")
            self.detail_labels["Longitude_deg"].setToolTip(format_lonlat(info["lon"], "lon"))
            self.detail_labels["Latitude_deg"].setText(f"{abs(info['lat']):.6f}° {lat_hemi}")
            self.detail_labels["Latitude_deg"].setToolTip(format_lonlat(info["lat"], "lat"))
        elif info["geo_status"] == "no_crs":
            self.detail_labels["Longitude_deg"].setText("请在上方选择坐标系")
            self.detail_labels["Longitude_deg"].setToolTip("Longitude_deg")
            self.detail_labels["Latitude_deg"].setText("请在上方选择坐标系")
            self.detail_labels["Latitude_deg"].setToolTip("Latitude_deg")
        elif info["geo_status"] == "out_of_domain":
            self.detail_labels["Longitude_deg"].setText("超出该坐标系范围（检查带号）")
            self.detail_labels["Longitude_deg"].setToolTip("Longitude_deg")
            self.detail_labels["Latitude_deg"].setText("超出该坐标系范围（检查带号）")
            self.detail_labels["Latitude_deg"].setToolTip("Latitude_deg")
        else:
            self.detail_labels["Longitude_deg"].setText("—")
            self.detail_labels["Longitude_deg"].setToolTip("Longitude_deg")
            self.detail_labels["Latitude_deg"].setText("—")
            self.detail_labels["Latitude_deg"].setToolTip("Latitude_deg")
        self.detail_labels["X"].setText(f"{info['x']:,.3f} m" if info["x"] is not None else "—")
        self.detail_labels["Y"].setText(f"{info['y']:,.3f} m" if info["y"] is not None else "—")
        self.detail_labels["Z_Base_m"].setText(f"{info['z_base']:,.3f} m" if info["z_base"] is not None else "—")
        self.detail_labels["Z_Top_m"].setText(f"{info['z_top']:,.3f} m" if info["z_top"] is not None else "—")
        self.detail_labels["GPS_Time_s"].setText(f"{info['gps_time']:,.2f} s" if info["gps_time"] is not None else "—")
        if info["crs"]:
            crs_label = f"{info['crs']} · {info['crs_name']}" if info["crs_name"] and info["crs_name"] != info["crs"] else info["crs"]
        else:
            crs_label = "未写入 CRS"
        self.detail_labels["RTK_CRS"].setText(crs_label)
        self.detail_labels["RTK_CRS_Source"].setText(CRS_SOURCE_TEXT.get(info["crs_source"], info["crs_source"]))
        parts = [f"完整点数 {int(row['NPoints']):,}"]
        if info["lon"] is not None and info["lat"] is not None:
            parts.append(f"{info['lon']:.6f}°E, {info['lat']:.6f}°N")
        elif info["x"] is not None and info["y"] is not None:
            parts.append(f"X {info['x']:,.2f}, Y {info['y']:,.2f}")
        if info["z_base"] is not None:
            parts.append(f"基高 {info['z_base']:.2f} m")
        self.tree_subtitle.setText(" · ".join(parts))

    def _copy_rtk(self):
        if not self.selected_id or self.selected_id not in self.rows:
            return
        info = self._tree_rtk_values(self.selected_id)
        lines = [
            f"TreeID: {self.selected_id}",
            f"RTK_CRS: {info['crs'] or '未指定'}",
            f"Longitude: {format_lonlat(info['lon'], 'lon')}",
            f"Latitude: {format_lonlat(info['lat'], 'lat')}",
            f"X_m: {info['x']:.3f}" if info["x"] is not None else "X_m: —",
            f"Y_m: {info['y']:.3f}" if info["y"] is not None else "Y_m: —",
            f"Z_Base_m: {info['z_base']:.3f}" if info["z_base"] is not None else "Z_Base_m: —",
            f"Z_Top_m: {info['z_top']:.3f}" if info["z_top"] is not None else "Z_Top_m: —",
        ]
        if info["gps_time"] is not None:
            lines.append(f"GPS_Time_s: {info['gps_time']:.2f}")
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText("\n".join(lines))
        self.status_changed.emit(f"已复制单木 {self.selected_id} 的 RTK 定位信息到剪贴板。")

    def _loaded(self, scene, error):
        self.busy_changed.emit(False)
        if error:
            self.status_changed.emit("点云加载未完成：" + error)
            return
        self.scene = scene
        self.rows = {int(row["TreeID"]): row for row in scene["rows"]}
        rtk = scene.get("rtk") or {}
        self._active_crs = str(rtk.get("crs") or "")
        self._active_crs_name = str(rtk.get("crs_name") or "")
        self._active_crs_source = str(rtk.get("crs_source") or "unknown")
        if not self._active_crs:
            settings = getattr(self.host, "settings", None)
            saved_crs = str(settings.value("metrics/fallback_crs", "") or "").strip() if settings is not None else ""
            if saved_crs:
                try:
                    crs = parse_crs_input(saved_crs)
                    epsg = crs.to_epsg()
                    self._active_crs = f"EPSG:{epsg}" if epsg else crs.to_string()
                    self._active_crs_name = ""
                    self._active_crs_source = "saved_default"
                except ValueError:
                    pass
        self._sync_crs_combo(self._active_crs)
        self.canvas.set_scene(scene)
        self.color.model().item(2).setEnabled(bool(scene["has_rgb"]))
        if not bool(scene["has_rgb"]) and self.color.currentData() == "rgb":
            self.color.setCurrentIndex(0)
        self._display_options()
        self.table.setSortingEnabled(False)
        self.table.blockSignals(True)
        self.table.setRowCount(len(scene["rows"]))
        for i, row in enumerate(scene["rows"]):
            for j, name in enumerate(("TreeID", "Height_m", "DBH_cm", "CrownDiameter_m", "NPoints", "ReviewRequired")):
                raw = row.get(name, "")
                if j == 5:
                    text = "需复核" if raw in (True, "True", "1") else "正常"
                    item = QTableWidgetItem(text)
                    item.setTextAlignment(Qt.AlignCenter)
                else:
                    value = float(raw) if raw not in ("", None) else -1.
                    text = (str(int(raw)) if j in (0, 4) else f"{value:.2f}") if value >= 0 else "—"
                    item = NumericItem(text)
                    item.setData(Qt.UserRole, int(raw) if j in (0, 4) else value)
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(i, j, item)
        self.table.blockSignals(False)
        self.table.setSortingEnabled(True)
        self.table.sortItems(0, Qt.AscendingOrder)
        self._update_summary_banner()
        self._filter()
        self._set_actions(True)
        self.status_changed.emit("实例工作台已就绪。点击树木可联动查看参数与 RTK 定位信息，双击独立查看。")
        self.loaded.emit(scene)

    def select_tree(self, tree_id):
        tree_id = int(tree_id)
        if tree_id not in self.rows:
            return
        if self.canvas.scene is not self.scene and tree_id != self.selected_id:
            self.show_overview()
        self.selected_id = tree_id
        row = self.rows[tree_id]
        self.canvas.select_tree(tree_id)
        self.tree_title.setText(f"单木 {tree_id}")
        for name, label in self.highlights.items():
            raw = row.get(name)
            label.setText(f"{float(raw):.2f}" if raw not in (None, "") else "—")
        flags = row.get("QualityFlags", "")
        translated = [self.quality_text.get(v.removeprefix("dbh_"), v) for v in flags.split("|") if v]
        self.quality.setText("；".join(translated) if translated else "未检出预设质量异常 · 自动估计仍需复核")
        self._update_rtk_panel(tree_id)
        for _, fields in FIELDS:
            for name, _, unit in fields:
                value = row.get(name, "")
                if value in ("", None):
                    text = "—"
                elif name == "DBH_status":
                    text = self.quality_text.get(value, value)
                elif unit == "点":
                    text = f"{int(value):,}"
                else:
                    number = float(value) * (100 if unit == "%" else 1)
                    text = f"{number:,.{3 if name in ('DBH_fit_rmse_m', 'StemVolume_m3') else 2}f} {unit}"
                self.detail_labels[name].setText(text)
        self.table.blockSignals(True)
        for i in range(self.table.rowCount()):
            if int(self.table.item(i, 0).text()) == tree_id:
                if not self.table.isRowHidden(i):
                    self.table.selectRow(i)
                    self.table.scrollToItem(self.table.item(i, 0))
                break
        self.table.blockSignals(False)
        self._set_actions(self.host.scene_worker is None)

    def show_instance(self):
        if not self.scene or not self.selected_id or self.host.scene_worker is not None:
            return
        self.canvas.isolate(True)
        self._detail_requested_id = self.selected_id
        if self.selected_id in self._detail_cache:
            self._instance_loaded(self._detail_cache[self.selected_id], "")
            return
        from PointCloud.forest_scene import load_instance
        self.status_changed.emit("正在从完整点云加载所选单木细节…")
        self._task(load_instance, (self.scene, self.selected_id), self._instance_loaded)

    def _instance_loaded(self, detail, error):
        self.busy_changed.emit(False)
        self._set_actions(True)
        if error:
            self.status_changed.emit("单木细节未加载：" + error)
            return
        tree_id = detail["detail_tree_id"]
        if len(self._detail_cache) >= 3:
            self._detail_cache.pop(next(iter(self._detail_cache)))
        self._detail_cache[tree_id] = detail
        if self.selected_id != tree_id or self._detail_requested_id != tree_id:
            return
        self.canvas.set_scene(detail)
        self.canvas.select_tree(tree_id)
        self.canvas.isolate(True)
        heights_available = bool(np.isfinite(detail['height']).any())
        self.normalized.setEnabled(heights_available)
        if not heights_available:
            self.normalized.setChecked(False)
        self.status_changed.emit(f"单木 {tree_id}：完整 {detail['detail_count']:,} 点，当前显示 {len(detail['ids']):,} 点。")

    def show_overview(self):
        if self.scene is None:
            return
        self._detail_requested_id = None
        self.normalized.setEnabled(True)
        self.canvas.set_scene(self.scene)
        self.canvas.select_tree(self.selected_id)
        self.canvas.isolate(False)

    def _table_selected(self):
        selected = self.table.selectionModel().selectedRows()
        if selected:
            self.select_tree(int(self.table.item(selected[0].row(), 0).text()))

    def _filter(self):
        needle = self.search.text().strip()
        for i in range(self.table.rowCount()):
            tree_id = self.table.item(i, 0).text()
            flagged = self.rows[int(tree_id)].get("ReviewRequired") in (True, "True", "1")
            self.table.setRowHidden(i, needle not in tree_id or (self.review_only.isChecked() and not flagged))

    def _display_options(self, *_):
        self.canvas.color_mode = self.color.currentData()
        self.canvas.show_ground = self.ground.isChecked()
        self.canvas.show_labels = self.labels.isChecked()
        self.canvas.edl = self.edl.isChecked()
        self.canvas.point_size = self.point_size.value()
        self.canvas.invalidate()

    def _height_view(self):
        self.canvas.normalized = self.normalized.isChecked()
        self.canvas.reset_view()

    def _snapshot(self):
        if not self.scene:
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存当前点云视图", str(Path(self.scene["root"]) / "实例视图.png"), "PNG (*.png)")
        if path:
            if not self.canvas.grab().save(path):
                QMessageBox.warning(self, "保存失败", "无法写入所选图片文件。")
            else:
                self.status_changed.emit("已保存当前点云视图：" + path)

    def _choose_export(self, all_trees):
        if not self.scene or self.host.scene_worker is not None:
            return
        parent = QFileDialog.getExistingDirectory(self, "选择实例导出位置（自动创建新目录）", self.scene["root"])
        if parent:
            self.export_to(parent, list(self.rows) if all_trees else [self.selected_id])

    def export_to(self, parent, tree_ids):
        from PointCloud.forest_scene import export_instances
        if self.scene:
            self.status_changed.emit("正在读取完整实例并保留原坐标与属性…")
            self._task(export_instances, (self.scene, tree_ids, parent), self._exported)

    def _exported(self, result, error):
        self.busy_changed.emit(False)
        self._set_actions(True)
        if error:
            self.status_changed.emit("实例导出未完成：" + error)
            return
        self.last_export = result
        self.status_changed.emit(f"已导出 {len(result['files'])} 个完整单木，点数与原属性读回校验通过：{result['output_directory']}")
