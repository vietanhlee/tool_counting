import json
import os
import sqlite3
import sys
from datetime import datetime, timezone

import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QIcon, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QStyle,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DB_PATH = "vehicle_counting.db"


class Database:
    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path)
        self._create_tables()

    def _create_tables(self):
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS session_results (
                image_path TEXT PRIMARY KEY,
                folder_path TEXT NOT NULL,
                image_name TEXT NOT NULL,
                auto_car INTEGER NOT NULL,
                auto_motorcycle INTEGER NOT NULL,
                final_car INTEGER NOT NULL,
                final_motorcycle INTEGER NOT NULL,
                boxes_json TEXT NOT NULL,
                is_saved INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def upsert_result(self, folder_path: str, item: dict):
        self.conn.execute(
            """
            INSERT INTO session_results (
                folder_path,
                image_name,
                image_path,
                auto_car,
                auto_motorcycle,
                final_car,
                final_motorcycle,
                boxes_json,
                is_saved,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(image_path) DO UPDATE SET
                folder_path=excluded.folder_path,
                image_path=excluded.image_path,
                auto_car=excluded.auto_car,
                auto_motorcycle=excluded.auto_motorcycle,
                final_car=excluded.final_car,
                final_motorcycle=excluded.final_motorcycle,
                boxes_json=excluded.boxes_json,
                is_saved=excluded.is_saved,
                updated_at=excluded.updated_at
            """,
            (
                folder_path,
                item["image_name"],
                item["image_path"],
                item["auto_counts"]["car"],
                item["auto_counts"]["motorcycle"],
                item["final_counts"]["car"],
                item["final_counts"]["motorcycle"],
                json.dumps(item["boxes"]),
                1 if item.get("is_saved", False) else 0,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self.conn.commit()

    def load_folder_session(self, folder_path: str):
        rows = self.conn.execute(
            """
            SELECT
                image_name,
                image_path,
                auto_car,
                auto_motorcycle,
                final_car,
                final_motorcycle,
                boxes_json,
                is_saved
            FROM session_results
            WHERE folder_path = ?
            ORDER BY image_name ASC
            """,
            (folder_path,),
        ).fetchall()

        items = []
        for row in rows:
            image_name, image_path, auto_car, auto_motorcycle, final_car, final_motorcycle, boxes_json, is_saved = row
            if not os.path.isfile(image_path):
                continue

            items.append(
                {
                    "image_name": image_name,
                    "image_path": image_path,
                    "boxes": json.loads(boxes_json),
                    "auto_counts": {"car": int(auto_car), "motorcycle": int(auto_motorcycle)},
                    "final_counts": {"car": int(final_car), "motorcycle": int(final_motorcycle)},
                    "is_saved": bool(is_saved),
                }
            )

        return items

    def close(self):
        self.conn.close()


class VehicleCountingApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vehicle Counting Tool - PyQt + SQLite")
        self.resize(1300, 800)

        self.db = Database(DB_PATH)
        self.model = None
        self.items = []
        self.current_index = -1
        self.current_folder = ""
        self.save_icon = self.style().standardIcon(QStyle.SP_DialogApplyButton)
        self.empty_icon = QIcon()

        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        root_layout = QVBoxLayout(central)

        config_group = QGroupBox("Configuration")
        config_layout = QGridLayout(config_group)

        self.model_path_edit = QLineEdit()
        model_btn = QPushButton("Browse Model")
        model_btn.clicked.connect(self._choose_model)

        self.folder_path_edit = QLineEdit()
        folder_btn = QPushButton("Browse Image Folder")
        folder_btn.clicked.connect(self._choose_folder)

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setSingleStep(0.01)
        self.conf_spin.setValue(0.25)

        self.auto_label_btn = QPushButton("Auto Label")
        self.auto_label_btn.clicked.connect(self._run_auto_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Idle")

        self.display_mode_combo = QComboBox()
        self.display_mode_combo.addItem("Only image", "none")
        self.display_mode_combo.addItem("BBox only (thin)", "bbox")
        self.display_mode_combo.addItem("Center dots only", "center")
        self.display_mode_combo.setCurrentIndex(1)
        self.display_mode_combo.currentIndexChanged.connect(self._show_current_image)

        self.filter_combo = QComboBox()
        self.filter_combo.addItem("All images", "all")
        self.filter_combo.addItem("Saved", "saved")
        self.filter_combo.addItem("Unsaved", "unsaved")
        self.filter_combo.currentIndexChanged.connect(self._rebuild_image_list)

        config_layout.addWidget(QLabel("YOLO model:"), 0, 0)
        config_layout.addWidget(self.model_path_edit, 0, 1)
        config_layout.addWidget(model_btn, 0, 2)

        config_layout.addWidget(QLabel("Image folder:"), 1, 0)
        config_layout.addWidget(self.folder_path_edit, 1, 1)
        config_layout.addWidget(folder_btn, 1, 2)

        config_layout.addWidget(QLabel("Confidence:"), 2, 0)
        config_layout.addWidget(self.conf_spin, 2, 1)
        config_layout.addWidget(self.auto_label_btn, 2, 2)

        config_layout.addWidget(QLabel("Display mode:"), 3, 0)
        config_layout.addWidget(self.display_mode_combo, 3, 1)
        config_layout.addWidget(QLabel("List filter:"), 3, 2)
        config_layout.addWidget(self.filter_combo, 3, 3)

        config_layout.addWidget(self.progress_bar, 4, 0, 1, 4)

        root_layout.addWidget(config_group)

        splitter = QSplitter(Qt.Horizontal)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        self.image_list = QListWidget()
        self.image_list.currentRowChanged.connect(self._on_image_selected)

        nav_layout = QHBoxLayout()
        prev_btn = QPushButton("Previous")
        prev_btn.clicked.connect(self._go_previous)
        next_btn = QPushButton("Next")
        next_btn.clicked.connect(self._go_next)
        nav_layout.addWidget(prev_btn)
        nav_layout.addWidget(next_btn)

        left_layout.addWidget(QLabel("Images"))
        left_layout.addWidget(self.image_list)
        left_layout.addLayout(nav_layout)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        self.image_preview = QLabel("No image loaded")
        self.image_preview.setAlignment(Qt.AlignCenter)
        self.image_preview.setMinimumSize(700, 500)
        self.image_preview.setStyleSheet("border: 1px solid #999;")

        count_group = QGroupBox("Counts")
        count_layout = QGridLayout(count_group)

        self.auto_car_label = QLabel("0")
        self.auto_motor_label = QLabel("0")

        self.final_car_spin = QSpinBox()
        self.final_car_spin.setRange(0, 9999)
        self.final_car_spin.valueChanged.connect(self._on_manual_count_changed)

        self.final_motor_spin = QSpinBox()
        self.final_motor_spin.setRange(0, 9999)
        self.final_motor_spin.valueChanged.connect(self._on_manual_count_changed)

        count_layout.addWidget(QLabel("Auto car:"), 0, 0)
        count_layout.addWidget(self.auto_car_label, 0, 1)
        count_layout.addWidget(QLabel("Auto motorcycle:"), 0, 2)
        count_layout.addWidget(self.auto_motor_label, 0, 3)

        count_layout.addWidget(QLabel("Final car:"), 1, 0)
        count_layout.addWidget(self.final_car_spin, 1, 1)
        count_layout.addWidget(QLabel("Final motorcycle:"), 1, 2)
        count_layout.addWidget(self.final_motor_spin, 1, 3)

        action_layout = QHBoxLayout()
        save_btn = QPushButton("Save Current")
        save_btn.clicked.connect(self._save_current)
        export_btn = QPushButton("Export JSON")
        export_btn.clicked.connect(self._export_json)

        action_layout.addWidget(save_btn)
        action_layout.addWidget(export_btn)

        right_layout.addWidget(self.image_preview)
        right_layout.addWidget(count_group)
        right_layout.addLayout(action_layout)

        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([320, 980])

        root_layout.addWidget(splitter)
        self.setCentralWidget(central)

    def _choose_model(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select YOLO model",
            "",
            "Model Files (*.pt *.onnx *.engine);;All Files (*)",
        )
        if file_path:
            self.model_path_edit.setText(file_path)

    def _choose_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select image folder")
        if folder_path:
            self.folder_path_edit.setText(folder_path)
            self.current_folder = folder_path
            self._load_existing_session(folder_path)

    def _load_existing_session(self, folder_path: str):
        items = self.db.load_folder_session(folder_path)
        if not items:
            self.items = []
            self.current_index = -1
            self._rebuild_image_list()
            self._show_current_image()
            return

        self.items = items
        self.current_index = 0
        self._rebuild_image_list(selected_index=0)
        self._show_current_image()
        QMessageBox.information(self, "Session loaded", f"Loaded {len(items)} images from previous session.")

    def _validate_inputs(self):
        model_path = self.model_path_edit.text().strip()
        image_folder = self.folder_path_edit.text().strip()

        if not model_path or not os.path.isfile(model_path):
            QMessageBox.warning(self, "Invalid input", "Please select a valid YOLO model path.")
            return None, None

        if not image_folder or not os.path.isdir(image_folder):
            QMessageBox.warning(self, "Invalid input", "Please select a valid image folder.")
            return None, None

        return model_path, image_folder

    def _rebuild_image_list(self, selected_index=None):
        self.image_list.blockSignals(True)
        self.image_list.clear()

        filter_mode = self.filter_combo.currentData()
        visible_indices = []

        for idx, item in enumerate(self.items):
            if filter_mode == "saved" and not item.get("is_saved", False):
                continue
            if filter_mode == "unsaved" and item.get("is_saved", False):
                continue
            visible_indices.append(idx)

            text = (
                f"{item['image_name']}  |  "
                f"A(C:{item['auto_counts']['car']} M:{item['auto_counts']['motorcycle']})  "
                f"F(C:{item['final_counts']['car']} M:{item['final_counts']['motorcycle']})"
            )
            list_item = QListWidgetItem(text)
            list_item.setData(Qt.UserRole, idx)
            list_item.setIcon(self.save_icon if item.get("is_saved", False) else self.empty_icon)
            self.image_list.addItem(list_item)

        target_index = selected_index if selected_index is not None else self.current_index
        target_row = -1
        for row, idx in enumerate(visible_indices):
            if idx == target_index:
                target_row = row
                break

        if target_row >= 0:
            self.image_list.setCurrentRow(target_row)
        elif self.image_list.count() > 0:
            self.image_list.setCurrentRow(0)
            self.current_index = int(self.image_list.item(0).data(Qt.UserRole))
        else:
            self.current_index = -1

        self.image_list.blockSignals(False)

    def _run_auto_label(self):
        model_path, image_folder = self._validate_inputs()
        if not model_path:
            return

        try:
            self.model = YOLO(model_path)
        except Exception as ex:
            QMessageBox.critical(self, "Model error", f"Cannot load model:\n{ex}")
            return

        image_files = sorted(
            [
                os.path.join(image_folder, f)
                for f in os.listdir(image_folder)
                if os.path.splitext(f.lower())[1] in IMAGE_EXTENSIONS
            ]
        )

        if not image_files:
            QMessageBox.information(self, "No images", "No images found in selected folder.")
            return

        self.items = []
        self.current_folder = image_folder
        self._rebuild_image_list()

        conf = float(self.conf_spin.value())
        total = len(image_files)

        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Auto labeling %v/%m")
        self.auto_label_btn.setEnabled(False)

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for idx, image_path in enumerate(image_files, start=1):
                result = self.model.predict(source=image_path, conf=conf, verbose=False)[0]
                boxes = []
                auto_car = 0
                auto_motorcycle = 0

                if result.boxes is not None:
                    for box in result.boxes:
                        cls_id = int(box.cls.item())
                        xyxy = box.xyxy[0].tolist()
                        conf_score = float(box.conf.item())

                        if cls_id == 0:
                            label = "car"
                            auto_car += 1
                        elif cls_id == 1:
                            label = "motorcycle"
                            auto_motorcycle += 1
                        else:
                            continue

                        boxes.append(
                            {
                                "class_id": cls_id,
                                "label": label,
                                "confidence": conf_score,
                                "xyxy": [float(v) for v in xyxy],
                            }
                        )

                item = {
                    "image_name": os.path.basename(image_path),
                    "image_path": image_path,
                    "boxes": boxes,
                    "auto_counts": {"car": auto_car, "motorcycle": auto_motorcycle},
                    "final_counts": {"car": auto_car, "motorcycle": auto_motorcycle},
                    "is_saved": False,
                }

                self.items.append(item)
                self.db.upsert_result(self.current_folder, item)

                self.progress_bar.setValue(idx)
                QApplication.processEvents()
        except Exception as ex:
            QMessageBox.critical(self, "Inference error", f"Error while auto-labeling:\n{ex}")
            return
        finally:
            self.auto_label_btn.setEnabled(True)
            QApplication.restoreOverrideCursor()

        if self.items:
            self.current_index = 0
            self._rebuild_image_list(selected_index=0)

        self.progress_bar.setFormat("Completed")

        QMessageBox.information(
            self,
            "Done",
            "Auto-label completed. Review each image and adjust final counts if needed.",
        )

    def _draw_boxes(self, image_path: str, boxes: list):
        img = cv2.imread(image_path)
        if img is None:
            return None

        mode = self.display_mode_combo.currentData()
        if mode == "none":
            return img

        for box in boxes:
            x1, y1, x2, y2 = [int(v) for v in box["xyxy"]]
            color = (0, 255, 0) if box["class_id"] == 0 else (255, 128, 0)
            if mode == "bbox":
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
            elif mode == "center":
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                cv2.circle(img, (cx, cy), 3, color, -1)

        return img

    def _show_current_image(self):
        if self.current_index < 0 or self.current_index >= len(self.items):
            self.image_preview.setText("No image selected")
            return

        item = self.items[self.current_index]
        self.auto_car_label.setText(str(item["auto_counts"]["car"]))
        self.auto_motor_label.setText(str(item["auto_counts"]["motorcycle"]))

        self.final_car_spin.blockSignals(True)
        self.final_motor_spin.blockSignals(True)
        self.final_car_spin.setValue(int(item["final_counts"]["car"]))
        self.final_motor_spin.setValue(int(item["final_counts"]["motorcycle"]))
        self.final_car_spin.blockSignals(False)
        self.final_motor_spin.blockSignals(False)

        drawn = self._draw_boxes(item["image_path"], item["boxes"])
        if drawn is None:
            self.image_preview.setText(f"Cannot open image: {item['image_name']}")
            return

        rgb = cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        q_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)

        pixmap = QPixmap.fromImage(q_img)
        scaled = pixmap.scaled(
            self.image_preview.width(),
            self.image_preview.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.image_preview.setPixmap(scaled)

    def _refresh_list_text(self, index: int):
        if index < 0 or index >= len(self.items):
            return

        self._rebuild_image_list(selected_index=index)

    def _on_image_selected(self, row: int):
        if row < 0 or row >= self.image_list.count():
            return
        item = self.image_list.item(row)
        real_index = item.data(Qt.UserRole)
        if real_index is None:
            return
        self.current_index = int(real_index)
        self._show_current_image()

    def _on_manual_count_changed(self):
        if self.current_index < 0 or self.current_index >= len(self.items):
            return

        item = self.items[self.current_index]
        item["final_counts"]["car"] = int(self.final_car_spin.value())
        item["final_counts"]["motorcycle"] = int(self.final_motor_spin.value())
        item["is_saved"] = False
        self._refresh_list_text(self.current_index)

    def _save_current(self):
        if self.current_index < 0 or self.current_index >= len(self.items):
            return

        current_row = self.image_list.currentRow()
        filter_mode = self.filter_combo.currentData()

        item = self.items[self.current_index]
        item["is_saved"] = True
        self.db.upsert_result(self.current_folder, item)
        self._refresh_list_text(self.current_index)

        if self.image_list.count() == 0:
            return

        if current_row < 0:
            self.image_list.setCurrentRow(0)
            return

        if filter_mode == "unsaved":
            next_row = min(current_row, self.image_list.count() - 1)
        else:
            next_row = min(current_row + 1, self.image_list.count() - 1)

        self.image_list.setCurrentRow(next_row)

    def _go_previous(self):
        if self.image_list.count() == 0:
            return
        current_row = self.image_list.currentRow()
        new_row = max(0, current_row - 1)
        self.image_list.setCurrentRow(new_row)

    def _go_next(self):
        if self.image_list.count() == 0:
            return
        current_row = self.image_list.currentRow()
        new_row = min(self.image_list.count() - 1, current_row + 1)
        self.image_list.setCurrentRow(new_row)

    def _export_json(self):
        if not self.items:
            QMessageBox.information(self, "No data", "Please run auto-label first.")
            return

        mode_box = QMessageBox(self)
        mode_box.setWindowTitle("Export JSON")
        mode_box.setText("Chon pham vi du lieu can xuat")
        all_btn = mode_box.addButton("Xuat tat ca", QMessageBox.AcceptRole)
        saved_btn = mode_box.addButton("Chi xuat file da gan", QMessageBox.ActionRole)
        cancel_btn = mode_box.addButton(QMessageBox.Cancel)
        mode_box.setDefaultButton(all_btn)
        mode_box.exec_()

        clicked = mode_box.clickedButton()
        if clicked is None or clicked == cancel_btn:
            return

        export_saved_only = clicked == saved_btn
        source_items = self.items if not export_saved_only else [item for item in self.items if item.get("is_saved", False)]

        if not source_items:
            QMessageBox.information(self, "No data", "Khong co file da gan de xuat JSON.")
            return

        default_file_name = "vehicle_counts_saved.json" if export_saved_only else "vehicle_counts.json"

        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export JSON",
            default_file_name,
            "JSON Files (*.json)",
        )
        if not out_path:
            return

        data = []
        for item in source_items:
            data.append(
                {
                    "image_name": item["image_name"],
                    "motorcycle_count": int(item["final_counts"]["motorcycle"]),
                    "car_count": int(item["final_counts"]["car"]),
                }
            )

        try:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            QMessageBox.information(self, "Export success", f"JSON exported ({len(data)} items) to:\n{out_path}")
        except Exception as ex:
            QMessageBox.critical(self, "Export error", f"Cannot export JSON:\n{ex}")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._show_current_image()

    def closeEvent(self, event):
        self.db.close()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = VehicleCountingApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
