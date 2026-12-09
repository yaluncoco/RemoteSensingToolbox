"""Background training-data export for authoritative 3D instance segmentation models and lossless TXT/NumPy."""
from datetime import datetime
from pathlib import Path
import uuid

from PyQt5.QtCore import QThread, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (
    QCheckBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QProgressBar, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from PointCloud.cloudcompare import SegmentationCancelled
from PointCloud.forest_model_datasets import (
    MODEL_FORMATS, MODEL_FORMAT_MAP, QUALITY_MODES, ModelExportOptions,
)
from PointCloud.forestry_gui import IntegerInput, NumberInput, STAGES, TerrainInput
from Toolbox.soft_widgets import SoftScrollArea
from Toolbox.task_support import bind_task


RAW_FORMATS = (
    ("无损原始格式 · TXT（逐点世界坐标，14列）", "txt"),
    ("无损原始格式 · NumPy（points.npy + labels.npy）", "numpy"),
    ("无损原始格式 · TXT ＋ NumPy", "both"),
)

RAW_HINTS = {
    "txt": "逐点对齐的 14 列无表头文本，保留原始 float64 世界坐标与伪标签，支持无损互转。",
    "numpy": "points.npy (N×7 float64) + labels.npy (N×7 int64)，支持 memmap 分块读取与无损互转。",
    "both": "同时输出 TXT 与 NumPy，并逐点校验两者内容完全一致。",
}


class TrainingWorker(QThread):
    status_signal = pyqtSignal(object)
    finished_signal = pyqtSignal(object, str)

    def __init__(self, source, target, fmt, model_options=None):
        super().__init__()
        self.source, self.target, self.format, self.model_options = source, target, fmt, model_options

    def stop(self):
        self.requestInterruption()

    def run(self):
        from PointCloud.forestry_training import export_training
        try:
            if self.model_options is not None:
                result = export_training(
                    self.source, self.target, self.format,
                    cancelled=self.isInterruptionRequested,
                    notify=self.status_signal.emit,
                    model_options=self.model_options,
                )
            else:
                result = export_training(
                    self.source, self.target, self.format,
                    cancelled=self.isInterruptionRequested,
                    notify=self.status_signal.emit,
                )
            self.finished_signal.emit(result, "")
        except SegmentationCancelled as exc:
            self.finished_signal.emit({"cancelled": True}, str(exc))
        except Exception as exc:
            self.finished_signal.emit(None, str(exc))


class TrainingWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("训练数据导出 / 模型数据集转换")
        self.resize(860, 660)
        self.setMinimumSize(700, 520)
        self.worker, self.result = None, None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 16)
        outer.setSpacing(10)

        heading = QLabel("03 · 训练数据导出 / 主流 3D 模型数据集转换")
        heading.setStyleSheet("font-size:22px;font-weight:600")
        outer.addWidget(heading)

        intro = QLabel(
            "可将单木分割结果（01）、林业参数提取结果（02，带 ReviewRequired 质检标记）、已有训练目录或已标注 LAS/LAZ "
            "一键转为 Pointcept (PTv3 / Sonata)、ForestFormer3D / SegmentAnyTree、TreeLearn、Mask3D / OneFormer3D、"
            "SoftGroup / PointGroup、MMDetection3D、S3DIS 等主流 3D 实例分割模型数据集，或导出无损 TXT / NumPy。"
        )
        intro.setWordWrap(True)
        outer.addWidget(intro)

        scroll = SoftScrollArea()
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidgetResizable(True)
        self.inputs = QWidget()
        body = QVBoxLayout(self.inputs)
        body.setContentsMargins(0, 0, 6, 0)
        body.setSpacing(12)
        scroll.setWidget(self.inputs)
        outer.addWidget(scroll, 1)

        io_group = QGroupBox("源数据与输出模型格式")
        io_form = QFormLayout(io_group)
        io_form.setSpacing(10)

        self.source_edit = QLineEdit()
        self.source_edit.setPlaceholderText("分割目录 / 林业参数结果目录 / 已标注 LAZ（多目录可用 ; 分隔）")
        src_row = QHBoxLayout()
        src_row.addWidget(self.source_edit, 1)
        btn_dir = QPushButton("选择目录")
        btn_dir.clicked.connect(lambda: self._choose_source_dir(append=False))
        btn_add = QPushButton("追加样地")
        btn_add.setObjectName("secondaryButton")
        btn_add.setToolTip("批量添加多个样地结果目录，合并导出为统一数据集")
        btn_add.clicked.connect(lambda: self._choose_source_dir(append=True))
        btn_laz = QPushButton("选择 LAZ")
        btn_laz.setObjectName("secondaryButton")
        btn_laz.clicked.connect(self._choose_source_file)
        for btn in (btn_dir, btn_add, btn_laz):
            src_row.addWidget(btn)
        io_form.addRow("已有结果", src_row)

        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("选择输出父目录（每次自动创建带模型名称的新子目录）")
        out_row = QHBoxLayout()
        out_row.addWidget(self.output_edit, 1)
        btn_out = QPushButton("选择文件夹")
        btn_out.clicked.connect(lambda: self._choose(self.output_edit))
        out_row.addWidget(btn_out)
        io_form.addRow("输出位置", out_row)

        self.format = TerrainInput()
        for item in MODEL_FORMATS:
            self.format.addItem(item["title"], item["key"])
        for label, key in RAW_FORMATS:
            self.format.addItem(label, key)
        self.format.currentIndexChanged.connect(self._on_format_changed)
        io_form.addRow("目标格式", self.format)

        self.format_hint = QLabel("")
        self.format_hint.setWordWrap(True)
        self.format_hint.setObjectName("summaryLabel")
        io_form.addRow("格式说明", self.format_hint)
        body.addWidget(io_group)

        self.model_group = QGroupBox("3D 模型训练优化与质检过滤")
        mform = QFormLayout(self.model_group)
        mform.setSpacing(9)

        self.quality_mode = TerrainInput()
        for key, label in QUALITY_MODES:
            self.quality_mode.addItem(label, key)
        self.quality_mode.setCurrentIndex(0)
        self.quality_mode.setToolTip("默认忽略 ReviewRequired 树（train_mask=0），保留完整点云几何但屏蔽误标梯度")
        mform.addRow("伪标签质检", self.quality_mode)

        tile_row = QHBoxLayout()
        self.tile_size = NumberInput()
        self.tile_size.setDecimals(1)
        self.tile_size.setRange(0.0, 500.0)
        self.tile_size.setValue(20.0)
        self.tile_size.setSingleStep(5.0)
        self.tile_size.setSuffix(" m")
        self.tile_size.setToolTip("滑窗切块边长（0 表示整块样地不切分）")
        self.tile_overlap = NumberInput()
        self.tile_overlap.setDecimals(1)
        self.tile_overlap.setRange(0.0, 100.0)
        self.tile_overlap.setValue(4.0)
        self.tile_overlap.setSingleStep(1.0)
        self.tile_overlap.setSuffix(" m")
        tile_row.addWidget(QLabel("边长"))
        tile_row.addWidget(self.tile_size, 1)
        tile_row.addWidget(QLabel("重叠"))
        tile_row.addWidget(self.tile_overlap, 1)
        mform.addRow("滑窗切块", tile_row)

        sample_row = QHBoxLayout()
        self.voxel_size = NumberInput()
        self.voxel_size.setDecimals(3)
        self.voxel_size.setRange(0.0, 1.0)
        self.voxel_size.setValue(0.0)
        self.voxel_size.setSingleStep(0.01)
        self.voxel_size.setSuffix(" m")
        self.voxel_size.setToolTip("0 表示保持原始密度不降采样；显存紧张时可设为 0.02–0.05 m")
        self.min_tile_points = IntegerInput()
        self.min_tile_points.setRange(1, 10_000_000)
        self.min_tile_points.setValue(500)
        self.min_instance_points = IntegerInput()
        self.min_instance_points.setRange(1, 1_000_000)
        self.min_instance_points.setValue(50)
        sample_row.addWidget(QLabel("体素采样"))
        sample_row.addWidget(self.voxel_size, 1)
        sample_row.addWidget(QLabel("块最少点"))
        sample_row.addWidget(self.min_tile_points, 1)
        sample_row.addWidget(QLabel("树最少点"))
        sample_row.addWidget(self.min_instance_points, 1)
        mform.addRow("采样与过滤", sample_row)

        split_row = QHBoxLayout()
        self.val_ratio = NumberInput()
        self.val_ratio.setDecimals(2)
        self.val_ratio.setRange(0.0, 0.8)
        self.val_ratio.setValue(0.20)
        self.val_ratio.setSingleStep(0.05)
        self.test_ratio = NumberInput()
        self.test_ratio.setDecimals(2)
        self.test_ratio.setRange(0.0, 0.5)
        self.test_ratio.setValue(0.00)
        self.test_ratio.setSingleStep(0.05)
        split_row.addWidget(QLabel("验证集 (val)"))
        split_row.addWidget(self.val_ratio, 1)
        split_row.addWidget(QLabel("测试集 (test)"))
        split_row.addWidget(self.test_ratio, 1)
        mform.addRow("空间划分比例", split_row)

        self.compute_normals = QCheckBox("为切片估算点云法向（Mask3D / PTv3 推荐，耗时略增）")
        self.compute_normals.setChecked(False)
        mform.addRow("几何特征", self.compute_normals)

        qc_note = QLabel(
            "所有模型切片均自动在 float64 下减去 RTK 局部原点再转为 float32，并在 tile_origins.json 保存原始偏移，"
            "训练后可无损还原至 RTK 大坐标。数据集按空间连续区块划分 train / val / test，避免同树泄露。"
        )
        qc_note.setWordWrap(True)
        qc_note.setObjectName("summaryLabel")
        mform.addRow(qc_note)
        body.addWidget(self.model_group)
        body.addStretch()

        row = QHBoxLayout()
        self.run_button, self.cancel_button, self.folder_button = (
            QPushButton(s) for s in ("开始导出 / 转换", "取消", "打开结果")
        )
        self.cancel_button.setEnabled(False)
        self.folder_button.setEnabled(False)
        self.run_button.clicked.connect(self._start)
        self.cancel_button.clicked.connect(self._cancel)
        self.folder_button.clicked.connect(self._open)
        for button in (self.run_button, self.cancel_button, self.folder_button):
            row.addWidget(button)
        outer.addLayout(row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        outer.addWidget(self.progress)

        self.status = QLabel("就绪")
        self.status.setWordWrap(True)
        outer.addWidget(self.status)

        self._on_format_changed()

    def _on_format_changed(self, *_):
        key = self.format.currentData()
        is_model = key in MODEL_FORMAT_MAP
        self.model_group.setEnabled(is_model)
        if is_model:
            self.format_hint.setText(MODEL_FORMAT_MAP[key]["summary"])
        else:
            self.format_hint.setText(RAW_HINTS.get(key, ""))

    def use_segmentation_result(self, result):
        if self.worker is not None:
            return False
        self.source_edit.setText(result["output_directory"])
        self.output_edit.setText(result["output_directory"])
        self.result = None
        self.folder_button.setEnabled(False)
        self.progress.setValue(0)
        self.status.setText("已带入结果目录；选择目标模型格式与质检策略后点击“开始导出 / 转换”。")
        return True

    def _choose(self, edit):
        value = QFileDialog.getExistingDirectory(self, "选择目录", edit.text())
        if value:
            edit.setText(value)

    def _choose_source_dir(self, append=False):
        current = self.source_edit.text().strip()
        start = current.split(";")[0].strip() if current else ""
        value = QFileDialog.getExistingDirectory(self, "选择分割或参数结果目录", start)
        if not value:
            return
        if append and current:
            existing = [p.strip() for p in current.split(";") if p.strip()]
            if value not in existing:
                existing.append(value)
            self.source_edit.setText("; ".join(existing))
        else:
            self.source_edit.setText(value)
            if not self.output_edit.text().strip():
                self.output_edit.setText(str(Path(value).parent))

    def _choose_source_file(self):
        current = self.source_edit.text().strip()
        start = current.split(";")[0].strip() if current else ""
        path, _ = QFileDialog.getOpenFileName(self, "选择已标注的 LAS / LAZ 点云", start, "点云 (*.laz *.las);;所有文件 (*)")
        if path:
            self.source_edit.setText(path)
            if not self.output_edit.text().strip():
                self.output_edit.setText(str(Path(path).parent))

    def _collect_sources(self):
        raw = self.source_edit.text().strip()
        return [p.strip() for p in raw.split(";") if p.strip()]

    def _build_model_options(self, fmt_key):
        return ModelExportOptions(
            model_format=fmt_key,
            quality_mode=self.quality_mode.currentData(),
            tile_size=float(self.tile_size.value()),
            tile_overlap=float(self.tile_overlap.value()),
            voxel_size=float(self.voxel_size.value()),
            min_tile_points=int(self.min_tile_points.value()),
            min_instance_points=int(self.min_instance_points.value()),
            val_ratio=float(self.val_ratio.value()),
            test_ratio=float(self.test_ratio.value()),
            compute_normals=self.compute_normals.isChecked(),
        ).validate()

    def _start(self):
        if self.worker is not None:
            return
        sources = self._collect_sources()
        parent = self.output_edit.text().strip()
        if not sources or not parent or not Path(parent).is_dir():
            QMessageBox.warning(self, "目录无效", "请选择存在的已有结果目录/点云文件和输出父目录。")
            return
        missing = [s for s in sources if not Path(s).exists()]
        if missing:
            QMessageBox.warning(self, "路径不存在", "以下源路径不存在：\n" + "\n".join(missing))
            return

        fmt_key = self.format.currentData()
        is_model = fmt_key in MODEL_FORMAT_MAP
        model_options = None
        if is_model:
            try:
                model_options = self._build_model_options(fmt_key)
            except ValueError as exc:
                QMessageBox.warning(self, "参数检查", str(exc))
                return
            source_arg = sources if len(sources) > 1 else sources[0]
            prefix = f"dataset_{fmt_key}_"
        else:
            if len(sources) > 1 or not Path(sources[0]).is_dir():
                QMessageBox.warning(self, "目录无效", "无损 TXT / NumPy 转换需要选择单个结果目录。")
                return
            source_arg = sources[0]
            prefix = "training_"

        target = Path(parent) / (prefix + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8])
        self.result = None
        self.folder_button.setEnabled(False)
        self.worker = TrainingWorker(source_arg, target, fmt_key, model_options=model_options)
        self.worker.status_signal.connect(self._status)
        bind_task(self, "worker", self._finished)
        self.run_button.setEnabled(False)
        self.inputs.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setRange(0, 0)
        self.status.setText("正在检查源数据完整性…")
        self.worker.start()

    def _status(self, data):
        stage_text = STAGES.get(data.get("stage"), data.get("stage", "正在处理"))
        pts = data.get("points")
        tot = data.get("total")
        if pts is not None and tot is not None:
            self.status.setText(f"{stage_text} {pts:,} / {tot:,}")
        else:
            self.status.setText(stage_text)

    def _cancel(self):
        if self.worker:
            self.worker.stop()
            self.cancel_button.setEnabled(False)

    def _finished(self, result=None, error=""):
        self.run_button.setEnabled(True)
        self.inputs.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(0 if error else 1)
        if error:
            self.status.setText(error)
            if not (result and result.get("cancelled")):
                QMessageBox.warning(self, "转换未完成", error)
            return
        self.result = result
        self.folder_button.setEnabled(True)
        if result.get("schema") == "forest-model-dataset-1":
            splits = result["splits"]
            self.status.setText(
                f"已导出 {MODEL_FORMAT_MAP[result['model_format']]['short']} 数据集："
                f"{result['tile_count']} 个切片（train {splits['train']} / val {splits['val']} / test {splits['test']}），"
                f"共 {result['exported_points']:,} 点（参与训练 {result['eligible_points']:,} 点，忽略 {result['ignored_points']:,} 点），"
                f"{result['exported_tree_instances']} 棵有效单木实例。\n{result['directory']}"
            )
        else:
            self.status.setText(f"已完成 {result['point_count']:,} 点，逐点对齐校验通过。\n" + result["directory"])

    def _open(self):
        if self.result:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.result["directory"]))
