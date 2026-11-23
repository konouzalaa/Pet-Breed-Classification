
import sys
import os
import cv2
import numpy as np
import pandas as pd

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QTabWidget, QTableWidget,
    QTableWidgetItem, QFileDialog, QMessageBox, QGroupBox,
    QDialog, QHeaderView, QLineEdit, QSlider, QSizePolicy,
    QStackedWidget
)

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap

from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from src.features.colour_features import colour_features
from src.features.lbp import calculate_uniform_lbp, lbp_features


# -------------------- COLOUR PALETTE --------------------

BG = "#10142D"
HEADER = "#0A0E24"
CARD = "#1C2345"
CARD_LIGHT = "#252D55"

PURPLE = "#9565FF"
PURPLE_HOVER = "#7D4DE5"
PINK = "#FF5CA8"
PINK_HOVER = "#E94791"

TEAL = "#35D6C3"
GOLD = "#FFC857"

TEXT = "#F4F2FF"
MUTED = "#A9B1D1"
BORDER = "#39436F"


class VisionLab(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("VisionLab | Computer Vision")
        self.setMinimumSize(1100, 750)
        self.resize(1450, 900)

        self.original_image = None
        self.current_image = None
        self.current_lbp_map = None
        self.image_name = ""

        self.train_df = pd.read_csv(
            "data/splits/train.txt",
            sep=r"\s+",
            header=None
        )

        self.timer = QTimer()
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.update_features)

        self.build_interface()

    # -------------------- MAIN INTERFACE --------------------

    def build_interface(self):

        central = QWidget()
        central.setStyleSheet(f"background-color: {BG};")

        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(16, 14, 16, 14)
        main_layout.setSpacing(12)

        # Main content: image workspace on the left, information on the right
        workspace = QHBoxLayout()
        workspace.setSpacing(14)

        # ---------------- LEFT SIDE ----------------

        left_panel = QVBoxLayout()
        left_panel.setSpacing(10)

        # Feature tabs
        self.tabs = QTabWidget()
        self.tabs.addTab(self.create_colour_tab(), "COLOUR FEATURES")
        self.tabs.addTab(self.create_lbp_tab(), "LBP FEATURES")

        self.tabs.currentChanged.connect(self.change_information_panel)

        left_panel.addWidget(self.tabs, 1)

        # Image controls below the previews
        controls_box = QGroupBox("IMAGE CONTROLS")
        controls_layout = QVBoxLayout(controls_box)
        controls_layout.setContentsMargins(12, 14, 12, 12)
        controls_layout.setSpacing(10)

        # First row: image number and buttons
        image_row = QHBoxLayout()
        image_row.setSpacing(8)

        self.image_number = QLineEdit("1")
        self.image_number.setPlaceholderText("Image number")
        self.image_number.setFixedWidth(110)
        self.image_number.setFixedHeight(39)

        load_button = QPushButton("LOAD TRAINING IMAGE")
        load_button.setFixedHeight(39)
        load_button.setMinimumWidth(175)
        load_button.setStyleSheet(f"""
            QPushButton {{
                background-color: {PURPLE};
                color: white;
                border: none;
                border-radius: 8px;
                font-weight: bold;
                padding: 8px 12px;
            }}
            QPushButton:hover {{
                background-color: {PURPLE_HOVER};
            }}
        """)
        load_button.clicked.connect(self.load_training_image)

        browse_button = QPushButton("BROWSE IMAGE")
        browse_button.setFixedHeight(39)
        browse_button.setMinimumWidth(135)
        browse_button.setStyleSheet(f"""
            QPushButton {{
                background-color: {PINK};
                color: white;
                border: none;
                border-radius: 8px;
                font-weight: bold;
                padding: 8px 12px;
            }}
            QPushButton:hover {{
                background-color: {PINK_HOVER};
            }}
        """)
        browse_button.clicked.connect(self.browse_image)

        image_row.addWidget(self.image_number)
        image_row.addWidget(load_button)
        image_row.addWidget(browse_button)
        image_row.addStretch()

        controls_layout.addLayout(image_row)

        # Second row: contrast slider
        contrast_row = QHBoxLayout()
        contrast_row.setSpacing(10)

        contrast_label = QLabel("CONTRAST")
        contrast_label.setStyleSheet(
            f"color: {TEXT}; font-weight: bold;"
        )

        self.contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self.contrast_slider.setRange(-100, 100)
        self.contrast_slider.setValue(0)
        self.contrast_slider.valueChanged.connect(
            lambda: self.timer.start(180)
        )

        self.contrast_value = QLabel("0")
        self.contrast_value.setFixedWidth(30)
        self.contrast_value.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self.contrast_value.setStyleSheet(
            f"color: {PINK}; font-weight: bold;"
        )

        reset_button = QPushButton("RESET")
        reset_button.setFixedWidth(75)
        reset_button.setFixedHeight(34)
        reset_button.setStyleSheet(f"""
            QPushButton {{
                background-color: {GOLD};
                color: {HEADER};
                border: none;
                border-radius: 7px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: #E9AC38;
            }}
        """)
        reset_button.clicked.connect(self.reset_contrast)

        contrast_row.addWidget(contrast_label)
        contrast_row.addWidget(self.contrast_slider, 1)
        contrast_row.addWidget(self.contrast_value)
        contrast_row.addWidget(reset_button)

        controls_layout.addLayout(contrast_row)

        left_panel.addWidget(controls_box)

        # ---------------- RIGHT SIDE ----------------

        right_panel = QVBoxLayout()
        right_panel.setSpacing(10)

        self.information_stack = QStackedWidget()

        # Colour statistics panel
        colour_panel = QWidget()
        colour_layout = QVBoxLayout(colour_panel)
        colour_layout.setContentsMargins(0, 0, 0, 0)

        stats_box = QGroupBox("COLOUR STATISTICS")
        stats_layout = QVBoxLayout(stats_box)

        self.colour_table = QTableWidget(4, 6)

        self.colour_table.setHorizontalHeaderLabels(
            ["R", "G", "B", "H", "S", "V"]
        )

        self.colour_table.setVerticalHeaderLabels(
            ["Mean", "Std", "Skewness", "Kurtosis"]
        )

        self.colour_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        self.colour_table.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )

        self.colour_table.setMinimumHeight(260)
        self.colour_table.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )

        stats_layout.addWidget(self.colour_table)
        colour_layout.addWidget(stats_box)

        # LBP information panel
        lbp_panel = QWidget()
        lbp_layout = QVBoxLayout(lbp_panel)
        lbp_layout.setContentsMargins(0, 0, 0, 0)

        lbp_box = QGroupBox("LBP INFORMATION")
        lbp_box_layout = QVBoxLayout(lbp_box)

        self.lbp_info = QLabel(
            "Load an image to calculate LBP features."
        )

        self.lbp_info.setAlignment(
            Qt.AlignmentFlag.AlignTop |
            Qt.AlignmentFlag.AlignLeft
        )

        self.lbp_info.setWordWrap(True)
        self.lbp_info.setStyleSheet(f"""
            color: {TEXT};
            font-size: 11pt;
            padding: 12px;
            line-height: 1.5;
        """)

        lbp_box_layout.addWidget(self.lbp_info)
        lbp_layout.addWidget(lbp_box)

        self.information_stack.addWidget(colour_panel)
        self.information_stack.addWidget(lbp_panel)

        right_panel.addWidget(self.information_stack, 1)

        # Histogram buttons
        self.colour_hist_button = QPushButton(
            "VIEW COLOUR HISTOGRAMS"
        )
        self.colour_hist_button.setFixedHeight(43)
        self.colour_hist_button.setStyleSheet(f"""
            QPushButton {{
                background-color: {PINK};
                color: white;
                border: none;
                border-radius: 8px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {PINK_HOVER};
            }}
        """)
        self.colour_hist_button.clicked.connect(
            self.show_colour_histograms
        )

        self.lbp_hist_button = QPushButton(
            "VIEW LBP HISTOGRAMS"
        )
        self.lbp_hist_button.setFixedHeight(43)
        self.lbp_hist_button.setStyleSheet(f"""
            QPushButton {{
                background-color: {PURPLE};
                color: white;
                border: none;
                border-radius: 8px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {PURPLE_HOVER};
            }}
        """)
        self.lbp_hist_button.clicked.connect(
            self.show_lbp_histograms
        )

        right_panel.addWidget(self.colour_hist_button)
        right_panel.addWidget(self.lbp_hist_button)

        workspace.addLayout(left_panel, 7)
        workspace.addLayout(right_panel, 4)

        main_layout.addLayout(workspace, 1)

        # Status at the bottom
        self.status_label = QLabel(
            "Load an image to start exploring features."
        )
        self.status_label.setStyleSheet(f"""
            color: {MUTED};
            padding: 4px;
            font-size: 9pt;
        """)

        main_layout.addWidget(self.status_label)

        self.setCentralWidget(central)

        self.apply_styles()

        self.change_information_panel(0)

    # -------------------- STYLING --------------------

    def apply_styles(self):

        self.setStyleSheet(f"""
            QMainWindow {{
                background-color: {BG};
            }}

            QGroupBox {{
                background-color: {CARD};
                border: 1px solid {BORDER};
                border-radius: 11px;
                margin-top: 14px;
                padding: 9px;
                font-weight: bold;
                color: {TEXT};
            }}

            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 13px;
                padding: 0 6px;
                color: {PINK};
            }}

            QTabWidget::pane {{
                background-color: {CARD};
                border: 1px solid {BORDER};
                border-radius: 10px;
            }}

            QTabBar::tab {{
                background-color: {CARD_LIGHT};
                color: {MUTED};
                padding: 11px 22px;
                margin-right: 5px;
                border-radius: 7px;
                font-weight: bold;
            }}

            QTabBar::tab:selected {{
                background-color: {PURPLE};
                color: white;
            }}

            QTabBar::tab:hover:!selected {{
                background-color: #394165;
                color: {TEXT};
            }}

            QLineEdit {{
                background-color: {CARD_LIGHT};
                border: 1px solid {BORDER};
                border-radius: 7px;
                padding: 8px;
                color: {TEXT};
            }}

            QLineEdit:focus {{
                border: 2px solid {PURPLE};
            }}

            QSlider::groove:horizontal {{
                height: 6px;
                background: #394165;
                border-radius: 3px;
            }}

            QSlider::handle:horizontal {{
                background: {PINK};
                width: 17px;
                margin: -6px 0;
                border-radius: 8px;
            }}

            QTableWidget {{
                background-color: {CARD_LIGHT};
                alternate-background-color: {CARD};
                border: 1px solid {BORDER};
                border-radius: 8px;
                gridline-color: {BORDER};
                color: {TEXT};
                selection-background-color: {PURPLE};
            }}

            QHeaderView::section {{
                background-color: #343D69;
                color: {PINK};
                padding: 9px 5px;
                border: none;
                font-weight: bold;
            }}
        """)

    # -------------------- COLOUR TAB --------------------

    def create_colour_tab(self):

        tab = QWidget()

        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        previews = QHBoxLayout()
        previews.setSpacing(10)

        self.original_preview = self.create_preview(
            "ORIGINAL IMAGE"
        )

        self.adjusted_preview = self.create_preview(
            "ADJUSTED IMAGE"
        )

        previews.addWidget(
            self.original_preview["container"],
            1
        )

        previews.addWidget(
            self.adjusted_preview["container"],
            1
        )

        layout.addLayout(previews, 1)

        return tab

    # -------------------- LBP TAB --------------------

    def create_lbp_tab(self):

        tab = QWidget()

        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        previews = QHBoxLayout()
        previews.setSpacing(10)

        self.lbp_original_preview = self.create_preview(
            "ORIGINAL IMAGE"
        )

        self.lbp_map_preview = self.create_preview(
            "UNIFORM LBP MAP"
        )

        previews.addWidget(
            self.lbp_original_preview["container"],
            1
        )

        previews.addWidget(
            self.lbp_map_preview["container"],
            1
        )

        layout.addLayout(previews, 1)

        return tab

    # -------------------- IMAGE PREVIEW --------------------

    def create_preview(self, heading):

        container = QWidget()

        container.setStyleSheet(f"""
            background-color: {CARD};
            border-radius: 10px;
        """)

        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        title = QLabel(heading)

        title.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        title.setStyleSheet(f"""
            color: {PINK};
            font-weight: bold;
            font-size: 11pt;
            letter-spacing: 1px;
            padding: 7px;
        """)

        image_label = QLabel("No image loaded")

        image_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        image_label.setMinimumSize(250, 300)

        image_label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )

        image_label.setStyleSheet(f"""
            background-color: {HEADER};
            border: 1px solid {BORDER};
            border-radius: 9px;
            color: {MUTED};
            font-size: 11pt;
        """)

        layout.addWidget(title)
        layout.addWidget(image_label, 1)

        return {
            "container": container,
            "image": image_label
        }

    # -------------------- TAB SWITCHING --------------------

    def change_information_panel(self, index):

        self.information_stack.setCurrentIndex(index)

        self.colour_hist_button.setVisible(index == 0)
        self.lbp_hist_button.setVisible(index == 1)

    # -------------------- IMAGE LOADING --------------------

    def load_training_image(self):

        try:
            number = int(self.image_number.text())

            if number < 1 or number > len(self.train_df):
                raise ValueError

            image_name = self.train_df.iloc[number - 1, 0]
            label = self.train_df.iloc[number - 1, 1]

            image_path = os.path.join(
                "data",
                "raw",
                "oxford_iiit_pet",
                "images",
                str(image_name) + ".jpg"
            )

            image = cv2.imread(image_path)

            if image is None:
                raise FileNotFoundError(image_path)

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            self.set_image(
                image,
                f"Training image {number} | Label: {label}"
            )

        except ValueError:
            QMessageBox.warning(
                self,
                "Invalid image number",
                f"Enter a number between 1 and {len(self.train_df)}."
            )

        except Exception as error:
            QMessageBox.critical(
                self,
                "Loading error",
                str(error)
            )

    def browse_image(self):

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select an image",
            "",
            "Images (*.jpg *.jpeg *.png *.bmp)"
        )

        if not path:
            return

        image = cv2.imread(path)

        if image is None:
            QMessageBox.warning(
                self,
                "Error",
                "Could not load the selected image."
            )
            return

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        self.set_image(
            image,
            os.path.basename(path)
        )

    def set_image(self, image, name):

        self.original_image = image.copy()
        self.current_image = image.copy()
        self.image_name = name

        self.contrast_slider.blockSignals(True)
        self.contrast_slider.setValue(0)
        self.contrast_slider.blockSignals(False)

        self.update_features()

    # -------------------- CONTRAST --------------------

    def reset_contrast(self):

        self.contrast_slider.setValue(0)

    def update_contrast(self):

        if self.original_image is None:
            return

        value = self.contrast_slider.value()
        self.contrast_value.setText(str(value))

        factor = 1 + value / 100

        adjusted = (
            (self.original_image.astype(np.float32) - 127.5)
            * factor + 127.5
        )

        self.current_image = np.clip(
            adjusted,
            0,
            255
        ).astype(np.uint8)

    # -------------------- FEATURE CALCULATION --------------------

    def update_features(self):

        if self.original_image is None:
            return

        self.update_contrast()

        colour_vector = colour_features(
            self.current_image
        )

        self.current_lbp_map = calculate_uniform_lbp(
            self.current_image
        )

        lbp_vector = lbp_features(
            self.current_image
        )

        self.display_all_images()

        self.update_colour_statistics(
            colour_vector
        )

        self.lbp_info.setText(
            f"Uniform LBP feature count: {len(lbp_vector)}\n\n"
            f"LBP map shape: {self.current_lbp_map.shape}\n\n"
            f"Minimum label: {self.current_lbp_map.min()}\n\n"
            f"Maximum label: {self.current_lbp_map.max()}\n\n"
            f"Histogram structure:\n"
            f"• Full-image histogram: 59 bins\n"
            f"• Four grid histograms: 59 bins each\n\n"
            f"Total features: {len(lbp_vector)}"
        )

        self.status_label.setText(
            f"Current image: {self.image_name}   |   "
            f"Image shape: {self.current_image.shape}   |   "
            f"Contrast: {self.contrast_slider.value()}"
        )

    # -------------------- IMAGE DISPLAY --------------------

    def display_image(self, label, image):

        if image is None:
            return

        if len(image.shape) == 2:
            image = cv2.cvtColor(
                image,
                cv2.COLOR_GRAY2RGB
            )

        image = np.ascontiguousarray(image)

        height, width, channels = image.shape

        q_image = QImage(
            image.data,
            width,
            height,
            width * channels,
            QImage.Format.Format_RGB888
        ).copy()

        pixmap = QPixmap.fromImage(q_image)

        label.setPixmap(
            pixmap.scaled(
                label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
        )

    def display_all_images(self):

        if self.original_image is None:
            return

        self.display_image(
            self.original_preview["image"],
            self.original_image
        )

        self.display_image(
            self.adjusted_preview["image"],
            self.current_image
        )

        self.display_image(
            self.lbp_original_preview["image"],
            self.original_image
        )

        if self.current_lbp_map is not None:
            self.display_image(
                self.lbp_map_preview["image"],
                self.current_lbp_map * 4
            )

    def resizeEvent(self, event):

        super().resizeEvent(event)

        if self.current_image is not None:
            QTimer.singleShot(
                50,
                self.display_all_images
            )

    # -------------------- COLOUR STATISTICS --------------------

    def update_colour_statistics(self, features):

        statistics = np.array(
            features[:24]
        ).reshape(4, 6)

        for row in range(4):

            for column in range(6):

                item = QTableWidgetItem(
                    f"{statistics[row, column]:.3f}"
                )

                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter
                )

                self.colour_table.setItem(
                    row,
                    column,
                    item
                )

    # -------------------- COLOUR HISTOGRAMS --------------------

    def show_colour_histograms(self):

        if self.current_image is None:
            QMessageBox.information(
                self,
                "No image",
                "Load an image first."
            )
            return

        hsv = cv2.cvtColor(
            self.current_image,
            cv2.COLOR_RGB2HSV
        )

        channels = [
            self.current_image[:, :, 0],
            self.current_image[:, :, 1],
            self.current_image[:, :, 2],
            hsv[:, :, 0]
        ]

        names = ["Red", "Green", "Blue", "Hue"]
        colours = [PINK, TEAL, PURPLE, GOLD]

        dialog = QDialog(self)
        dialog.setWindowTitle("Colour Histograms")
        dialog.resize(950, 650)
        dialog.setStyleSheet(
            f"background-color: {BG};"
        )

        layout = QVBoxLayout(dialog)

        figure = Figure(figsize=(10, 6))
        figure.patch.set_facecolor(BG)

        canvas = FigureCanvas(figure)

        for i in range(4):

            axis = figure.add_subplot(2, 2, i + 1)
            axis.set_facecolor(CARD)

            value_range = (
                (0, 180) if i == 3 else (0, 256)
            )

            histogram = np.histogram(
                channels[i],
                bins=16,
                range=value_range
            )[0]

            histogram = histogram / histogram.sum()

            axis.bar(
                range(16),
                histogram,
                color=colours[i],
                width=0.85
            )

            axis.set_title(
                names[i],
                color=TEXT
            )

            axis.set_xlabel(
                "Bin",
                color=TEXT
            )

            axis.set_ylabel(
                "Normalized frequency",
                color=TEXT
            )

            axis.tick_params(colors=MUTED)
            axis.grid(alpha=0.2)

        figure.tight_layout()
        layout.addWidget(canvas)

        dialog.exec()

    # -------------------- LBP HISTOGRAMS --------------------

    def show_lbp_histograms(self):

        if self.current_image is None:
            QMessageBox.information(
                self,
                "No image",
                "Load an image first."
            )
            return

        valid = self.current_lbp_map[1:-1, 1:-1]

        rows = np.array_split(
            valid,
            2,
            axis=0
        )

        regions = [valid]

        for row in rows:
            regions.extend(
                np.array_split(
                    row,
                    2,
                    axis=1
                )
            )

        titles = [
            "Full Image",
            "Top Left",
            "Top Right",
            "Bottom Left",
            "Bottom Right"
        ]

        dialog = QDialog(self)
        dialog.setWindowTitle("LBP Histograms")
        dialog.resize(1100, 650)
        dialog.setStyleSheet(
            f"background-color: {BG};"
        )

        layout = QVBoxLayout(dialog)

        figure = Figure(figsize=(12, 6))
        figure.patch.set_facecolor(BG)

        canvas = FigureCanvas(figure)

        for i, region in enumerate(regions):

            axis = figure.add_subplot(2, 3, i + 1)
            axis.set_facecolor(CARD)

            histogram = np.bincount(
                region.flatten(),
                minlength=59
            )

            histogram = histogram / histogram.sum()

            axis.bar(
                range(59),
                histogram,
                color=TEAL,
                width=0.85
            )

            axis.set_title(
                titles[i],
                color=TEXT
            )

            axis.set_xlabel(
                "LBP label",
                color=TEXT
            )

            axis.set_ylabel(
                "Normalized frequency",
                color=TEXT
            )

            axis.tick_params(colors=MUTED)
            axis.grid(alpha=0.2)

        figure.tight_layout()
        layout.addWidget(canvas)

        dialog.exec()


# -------------------- RUN APPLICATION --------------------

if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = VisionLab()
    window.showMaximized()

    sys.exit(app.exec())
