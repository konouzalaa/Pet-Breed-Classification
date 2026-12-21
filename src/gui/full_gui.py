import sys
import os
import cv2
import numpy as np
import pandas as pd

# ---- Segmentation modules ----
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from src.segmentation.model import build_segmentation_model
from src.segmentation.dataset import IMAGE_SIZE

# -------------------- GUI modules --------------------

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QGridLayout, QTabWidget, QTableWidget,
    QTableWidgetItem, QFileDialog, QMessageBox, QGroupBox,
    QDialog, QHeaderView, QLineEdit, QSlider, QSizePolicy,
    QStackedWidget
)

from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap

from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

# ---- Feature modules (adjust these paths if your file names differ) ----
from src.features.colour_features import colour_features
from src.features.lbp import (
    calculate_uniform_lbp, calculate_lbp_histogram
)
from src.features.glcm import calculate_glcm, calculate_glcm_statistics
from src.features.hog import (
    calculate_gradients, calculate_cell_histograms,
    normalize_blocks, pooled_hog_features
)


# -------------------- SETTINGS --------------------

# Longest side (in pixels) of the copy used for texture / gradient
# descriptors. LBP and HOG use pure Python loops, so this keeps them fast.
MAX_SIDE = 256

GLCM_ANGLES = [0, 45, 90, 135]
GLCM_LEVELS = 16
GLCM_DISTANCES = [1, 2, 3, 4]
GLCM_STAT_NAMES = [
    "Contrast", "Homogeneity", "Energy", "Correlation", "Entropy"
]

HOG_CELL = 8
HOG_BINS = 9
HOG_BLOCK = 2
HOG_POOL = 2

# Segmentation settings
SEG_CLASSES = ["Pet", "Background", "Border"]
SEG_COLORS = np.array([
    [255, 80, 80],    # Pet
    [50, 180, 80],    # Background
    [255, 220, 50],   # Border
], dtype=np.uint8)
SEG_CHECKPOINT = "results/segmentation/unet_resnet34_best.pth"
SEG_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
TEAL_HOVER = "#2BB8A6"
GOLD = "#FFC857"

TEXT = "#F4F2FF"
MUTED = "#A9B1D1"
BORDER = "#39436F"


def button_style(colour, hover, text_colour="white", radius=8):
    return f"""
        QPushButton {{
            background-color: {colour};
            color: {text_colour};
            border: none;
            border-radius: {radius}px;
            font-weight: bold;
            padding: 8px 12px;
        }}
        QPushButton:hover {{
            background-color: {hover};
        }}
    """


# -------------------- DESCRIPTOR COMPUTATION --------------------

def resize_for_features(image):
    """Downscale so the longest side is at most MAX_SIDE."""
    height, width = image.shape[:2]
    longest = max(height, width)

    if longest <= MAX_SIDE:
        return image

    scale = MAX_SIDE / longest
    new_size = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale)))
    )
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def build_lbp_vector(lbp_map):
    """Same structure as lbp_features(): full + 2x2 grid histograms."""
    valid = lbp_map[1:-1, 1:-1]

    vector = list(calculate_lbp_histogram(valid))

    for row in np.array_split(valid, 2, axis=0):
        for cell in np.array_split(row, 2, axis=1):
            vector.extend(calculate_lbp_histogram(cell))

    return np.array(vector, dtype=np.float64)


def hog_glyph_image(histograms, cell_px=16):
    """Draw one oriented-line glyph per HOG cell (edge direction)."""
    rows, cols, bins = histograms.shape

    image = np.zeros(
        (rows * cell_px, cols * cell_px, 3),
        dtype=np.uint8
    )

    max_value = histograms.max()
    if max_value <= 0:
        return image

    bin_width = 180 / bins
    colour = (53, 214, 195)  # TEAL in RGB

    for r in range(rows):
        for c in range(cols):
            cx = c * cell_px + cell_px / 2
            cy = r * cell_px + cell_px / 2

            for b in range(bins):
                strength = (histograms[r, c, b] / max_value) ** 0.5

                if strength < 0.08:
                    continue

                # Bin b is centred on b * bin_width degrees; the visible
                # edge is perpendicular to the gradient direction.
                angle = np.radians(b * bin_width + 90)
                half = strength * cell_px / 2

                dx = np.cos(angle) * half
                dy = np.sin(angle) * half

                cv2.line(
                    image,
                    (int(round(cx - dx)), int(round(cy - dy))),
                    (int(round(cx + dx)), int(round(cy + dy))),
                    colour,
                    1,
                    cv2.LINE_AA
                )

    return image


def compute_descriptors(image):
    """Calculate every descriptor needed by the GUI."""
    result = {}

    # ---- Colour (cheap, uses the full image) ----
    result["colour_vector"] = colour_features(image)

    # ---- Reduced copy for the slow descriptors ----
    small = resize_for_features(image)
    result["small_shape"] = small.shape

    # ---- LBP ----
    lbp_map = calculate_uniform_lbp(small)
    result["lbp_map"] = lbp_map
    result["lbp_vector"] = build_lbp_vector(lbp_map)

    # ---- GLCM ----
    glcms = []
    stats = []

    for distance in GLCM_DISTANCES:
        for angle in GLCM_ANGLES:
            glcm = calculate_glcm(
                small,
                distance=distance,
                angle=angle,
                levels=GLCM_LEVELS
            )

            glcms.append(glcm)
            stats.append(calculate_glcm_statistics(glcm))

    result["glcms"] = glcms
    result["glcm_stats"] = np.array(stats, dtype=np.float64)
    result["glcm_vector"] = result["glcm_stats"].flatten()

    # ---- Gradient / HOG ----
    magnitude, orientation = calculate_gradients(small)
    cell_hists = calculate_cell_histograms(
        magnitude, orientation, HOG_CELL, HOG_BINS
    )

    result["magnitude"] = magnitude
    result["orientation"] = orientation
    result["cell_histograms"] = cell_hists

    hog_vector = (
        normalize_blocks(cell_hists, HOG_BLOCK)
        if cell_hists.shape[0] >= HOG_BLOCK
        and cell_hists.shape[1] >= HOG_BLOCK
        else np.zeros(0)
    )
    result["hog_vector"] = hog_vector

    try:
        result["pooled_vector"] = pooled_hog_features(
            small, HOG_CELL, HOG_BINS, HOG_POOL
        )
    except Exception:
        result["pooled_vector"] = np.zeros(0)

    # ---- Images for display ----
    mag_max = magnitude.max()
    if mag_max > 0:
        mag_image = (magnitude / mag_max * 255).astype(np.uint8)
    else:
        mag_image = np.zeros_like(magnitude, dtype=np.uint8)
    result["magnitude_image"] = mag_image

    hsv = np.zeros((*magnitude.shape, 3), dtype=np.uint8)
    hsv[:, :, 0] = np.clip(orientation, 0, 179).astype(np.uint8)
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = mag_image
    result["orientation_image"] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    result["hog_glyphs"] = hog_glyph_image(cell_hists)

    return result


# -------------------- SEGMENTATION HELPERS --------------------

_segmentation_model = None


def load_segmentation_model():
    """Load the trained segmentation checkpoint once at startup."""
    global _segmentation_model

    model = build_segmentation_model(
        num_classes=len(SEG_CLASSES),
        pretrained=False
    ).to(SEG_DEVICE)

    checkpoint = torch.load(
        SEG_CHECKPOINT,
        map_location=SEG_DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _segmentation_model = model

    print("Segmentation checkpoint:", SEG_CHECKPOINT)
    print("Best epoch:", checkpoint.get("epoch"))
    print("Validation mIoU:", checkpoint.get("val_mean_iou"))


def run_segmentation(image_rgb):
    """Run the trained segmentation model on an RGB image.

    Returns a dict with:
        mask           H x W uint8 class indices
        colored_mask   H x W x 3 uint8
        overlay        H x W x 3 uint8
        fractions      dict[class_name -> fraction]
    """
    if _segmentation_model is None:
        raise RuntimeError("Segmentation model not loaded.")

    # Resize to training size and convert to tensor
    pil_image = Image.fromarray(image_rgb)
    resized = pil_image.resize(
        (IMAGE_SIZE[1], IMAGE_SIZE[0]),
        Image.Resampling.BILINEAR
    )

    tensor = TF.to_tensor(resized)
    tensor = TF.normalize(
        tensor,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ).unsqueeze(0).to(SEG_DEVICE)

    with torch.inference_mode():
        prediction = _segmentation_model(tensor).argmax(dim=1)[0]
        prediction = prediction.cpu().numpy().astype(np.uint8)

    # Resize mask back to original dimensions (nearest for class labels)
    mask_pil = Image.fromarray(prediction)
    mask_pil = mask_pil.resize(
        (image_rgb.shape[1], image_rgb.shape[0]),
        Image.Resampling.NEAREST
    )
    mask = np.array(mask_pil)

    colored = SEG_COLORS[mask]

    overlay = (
        0.55 * image_rgb.astype(np.float32)
        + 0.45 * colored.astype(np.float32)
    ).clip(0, 255).astype(np.uint8)

    fractions = {
        name: float((mask == i).mean())
        for i, name in enumerate(SEG_CLASSES)
    }

    return {
        "mask": mask,
        "colored_mask": colored,
        "overlay": overlay,
        "fractions": fractions,
    }


# -------------------- WORKER THREADS --------------------

class FeatureWorker(QThread):
    """Runs compute_descriptors off the GUI thread."""

    done = pyqtSignal(int, object)
    failed = pyqtSignal(int, str)

    def __init__(self, token, image):
        super().__init__()
        self.token = token
        self.image = image

    def run(self):
        try:
            self.done.emit(self.token, compute_descriptors(self.image))
        except Exception as error:
            self.failed.emit(self.token, str(error))


class SegmentationWorker(QThread):
    """Runs segmentation off the GUI thread."""

    done = pyqtSignal(int, object)
    failed = pyqtSignal(int, str)

    def __init__(self, token, image):
        super().__init__()
        self.token = token
        self.image = image

    def run(self):
        try:
            self.done.emit(self.token, run_segmentation(self.image))
        except Exception as error:
            self.failed.emit(self.token, str(error))


# -------------------- MAIN WINDOW --------------------

class VisionLab(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("VisionLab | Computer Vision")
        self.setMinimumSize(1100, 750)
        self.resize(1450, 900)

        self.original_image = None
        self.current_image = None
        self.image_name = ""
        self.results = None

        self.token = 0
        self.workers = set()

        self.seg_token = 0
        self.seg_workers = set()
        self.seg_results = None
        self.seg_model_ready = False

        self.train_df = pd.read_csv(
            "data/splits/train.txt",
            sep=r"\s+",
            header=None
        )

        # Attempt to load the segmentation model once at startup.
        try:
            load_segmentation_model()
            self.seg_model_ready = True
        except Exception as error:
            print("Segmentation model unavailable:", error)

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

        workspace = QHBoxLayout()
        workspace.setSpacing(14)

        # ---------------- LEFT SIDE ----------------

        left_panel = QVBoxLayout()
        left_panel.setSpacing(10)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.create_colour_tab(), "COLOUR")
        self.tabs.addTab(self.create_texture_tab(), "TEXTURE")
        self.tabs.addTab(self.create_gradient_tab(), "GRADIENT")
        self.tabs.addTab(self.create_segmentation_tab(), "SEGMENTATION")
        self.tabs.currentChanged.connect(self.change_information_panel)

        left_panel.addWidget(self.tabs, 1)

        controls_box = QGroupBox("IMAGE CONTROLS")
        controls_layout = QVBoxLayout(controls_box)
        controls_layout.setContentsMargins(12, 14, 12, 12)
        controls_layout.setSpacing(10)

        image_row = QHBoxLayout()
        image_row.setSpacing(8)

        self.image_number = QLineEdit("1")
        self.image_number.setPlaceholderText("Image number")
        self.image_number.setFixedWidth(110)
        self.image_number.setFixedHeight(39)

        load_button = QPushButton("LOAD TRAINING IMAGE")
        load_button.setFixedHeight(39)
        load_button.setMinimumWidth(175)
        load_button.setStyleSheet(button_style(PURPLE, PURPLE_HOVER))
        load_button.clicked.connect(self.load_training_image)

        browse_button = QPushButton("BROWSE IMAGE")
        browse_button.setFixedHeight(39)
        browse_button.setMinimumWidth(135)
        browse_button.setStyleSheet(button_style(PINK, PINK_HOVER))
        browse_button.clicked.connect(self.browse_image)

        image_row.addWidget(self.image_number)
        image_row.addWidget(load_button)
        image_row.addWidget(browse_button)
        image_row.addStretch()

        controls_layout.addLayout(image_row)

        contrast_row = QHBoxLayout()
        contrast_row.setSpacing(10)

        contrast_label = QLabel("CONTRAST")
        contrast_label.setStyleSheet(f"color: {TEXT}; font-weight: bold;")

        self.contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self.contrast_slider.setRange(-100, 100)
        self.contrast_slider.setValue(0)
        self.contrast_slider.valueChanged.connect(
            lambda: self.timer.start(180)
        )

        self.contrast_value = QLabel("0")
        self.contrast_value.setFixedWidth(30)
        self.contrast_value.setAlignment(Qt.AlignmentFlag.AlignCenter)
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
        self.information_stack.addWidget(self.create_colour_info())
        self.information_stack.addWidget(self.create_texture_info())
        self.information_stack.addWidget(self.create_gradient_info())
        self.information_stack.addWidget(self.create_segmentation_info())

        right_panel.addWidget(self.information_stack, 1)

        # Action buttons (visibility depends on the active tab)
        self.colour_hist_button = QPushButton("VIEW COLOUR HISTOGRAMS")
        self.colour_hist_button.setFixedHeight(43)
        self.colour_hist_button.setStyleSheet(
            button_style(PINK, PINK_HOVER)
        )
        self.colour_hist_button.clicked.connect(self.show_colour_histograms)

        self.lbp_hist_button = QPushButton("VIEW LBP HISTOGRAMS")
        self.lbp_hist_button.setFixedHeight(43)
        self.lbp_hist_button.setStyleSheet(
            button_style(PURPLE, PURPLE_HOVER)
        )
        self.lbp_hist_button.clicked.connect(self.show_lbp_histograms)

        self.glcm_button = QPushButton("VIEW GLCM MATRICES")
        self.glcm_button.setFixedHeight(43)
        self.glcm_button.setStyleSheet(button_style(PINK, PINK_HOVER))
        self.glcm_button.clicked.connect(self.show_glcm_matrices)

        self.gradient_button = QPushButton("VIEW GRADIENT HISTOGRAMS")
        self.gradient_button.setFixedHeight(43)
        self.gradient_button.setStyleSheet(
            button_style(PURPLE, PURPLE_HOVER)
        )
        self.gradient_button.clicked.connect(self.show_gradient_histograms)

        self.seg_button = QPushButton("RUN SEGMENTATION")
        self.seg_button.setFixedHeight(43)
        self.seg_button.setStyleSheet(
            button_style(TEAL, TEAL_HOVER, text_colour=HEADER)
        )
        self.seg_button.clicked.connect(self.run_segmentation)

        for button in (
            self.colour_hist_button, self.lbp_hist_button,
            self.glcm_button, self.gradient_button, self.seg_button
        ):
            right_panel.addWidget(button)

        workspace.addLayout(left_panel, 7)
        workspace.addLayout(right_panel, 4)

        main_layout.addLayout(workspace, 1)

        self.status_label = QLabel(
            "Load an image to start exploring descriptors."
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

            QTableCornerButton::section {{
                background-color: #343D69;
                border: none;
            }}
        """)

    # -------------------- TABS (LEFT) --------------------

    def create_colour_tab(self):

        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        previews = QHBoxLayout()
        previews.setSpacing(10)

        self.original_preview = self.create_preview("ORIGINAL IMAGE")
        self.adjusted_preview = self.create_preview("ADJUSTED IMAGE")

        previews.addWidget(self.original_preview["container"], 1)
        previews.addWidget(self.adjusted_preview["container"], 1)

        layout.addLayout(previews, 1)
        return tab

    def create_texture_tab(self):
        """Texture tab with LBP and GLCM sub-tabs."""

        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        self.texture_tabs = QTabWidget()

        # ---- LBP sub-tab ----
        lbp_page = QWidget()
        lbp_layout = QVBoxLayout(lbp_page)
        lbp_layout.setContentsMargins(8, 8, 8, 8)

        lbp_previews = QHBoxLayout()
        lbp_previews.setSpacing(10)

        self.lbp_original_preview = self.create_preview("ORIGINAL IMAGE")
        self.lbp_map_preview = self.create_preview("UNIFORM LBP MAP")

        lbp_previews.addWidget(self.lbp_original_preview["container"], 1)
        lbp_previews.addWidget(self.lbp_map_preview["container"], 1)
        lbp_layout.addLayout(lbp_previews, 1)

        # ---- GLCM sub-tab ----
        glcm_page = QWidget()
        glcm_layout = QVBoxLayout(glcm_page)
        glcm_layout.setContentsMargins(8, 8, 8, 8)

        glcm_previews = QHBoxLayout()
        glcm_previews.setSpacing(10)

        self.glcm_gray_preview = self.create_preview("GRAYSCALE (GLCM INPUT)")
        self.glcm_quant_preview = self.create_preview(
            f"QUANTISED ({GLCM_LEVELS} LEVELS)"
        )

        glcm_previews.addWidget(self.glcm_gray_preview["container"], 1)
        glcm_previews.addWidget(self.glcm_quant_preview["container"], 1)
        glcm_layout.addLayout(glcm_previews, 1)

        self.texture_tabs.addTab(lbp_page, "LBP")
        self.texture_tabs.addTab(glcm_page, "GLCM")

        layout.addWidget(self.texture_tabs, 1)
        return tab

    def create_gradient_tab(self):
        """2 x 2 grid: original, magnitude, orientation, HOG glyphs."""

        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        grid = QGridLayout()
        grid.setSpacing(10)

        small = (180, 140)

        self.grad_original_preview = self.create_preview(
            "ORIGINAL IMAGE", small
        )
        self.grad_magnitude_preview = self.create_preview(
            "GRADIENT MAGNITUDE", small
        )
        self.grad_orientation_preview = self.create_preview(
            "GRADIENT ORIENTATION", small
        )
        self.grad_hog_preview = self.create_preview(
            "HOG CELL GLYPHS", small
        )

        grid.addWidget(self.grad_original_preview["container"], 0, 0)
        grid.addWidget(self.grad_magnitude_preview["container"], 0, 1)
        grid.addWidget(self.grad_orientation_preview["container"], 1, 0)
        grid.addWidget(self.grad_hog_preview["container"], 1, 1)

        for r in range(2):
            grid.setRowStretch(r, 1)
        for c in range(2):
            grid.setColumnStretch(c, 1)

        layout.addLayout(grid, 1)
        return tab

    def create_segmentation_tab(self):
        """Segmentation tab: original + overlay previews."""

        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        previews = QHBoxLayout()
        previews.setSpacing(10)

        self.seg_original_preview = self.create_preview("ORIGINAL IMAGE")
        self.seg_overlay_preview = self.create_preview(
            "SEGMENTATION OVERLAY"
        )

        previews.addWidget(self.seg_original_preview["container"], 1)
        previews.addWidget(self.seg_overlay_preview["container"], 1)

        layout.addLayout(previews, 1)
        return tab

    # -------------------- INFO PANELS (RIGHT) --------------------

    def create_info_label(self, text):

        label = QLabel(text)
        label.setAlignment(
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft
        )
        label.setWordWrap(True)
        label.setStyleSheet(f"""
            color: {TEXT};
            font-size: 10.5pt;
            padding: 8px;
        """)
        return label

    def create_colour_info(self):

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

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

        self.colour_summary = self.create_info_label(
            "Load an image to calculate colour features."
        )
        stats_layout.addWidget(self.colour_summary)

        layout.addWidget(stats_box)
        return panel

    def create_texture_info(self):

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # LBP information
        lbp_box = QGroupBox("LBP INFORMATION")
        lbp_box_layout = QVBoxLayout(lbp_box)

        self.lbp_info = self.create_info_label(
            "Load an image to calculate LBP features."
        )
        lbp_box_layout.addWidget(self.lbp_info)

        # GLCM statistics
        glcm_box = QGroupBox("GLCM STATISTICS")
        glcm_layout = QVBoxLayout(glcm_box)

        self.glcm_table = QTableWidget(
            len(GLCM_DISTANCES) * len(GLCM_ANGLES) + 1, 5)
        self.glcm_table.setHorizontalHeaderLabels(GLCM_STAT_NAMES)
        self.glcm_table.setVerticalHeaderLabels(
            [
                f"d={distance}, {angle}°"
                for distance in GLCM_DISTANCES
                for angle in GLCM_ANGLES
            ] + ["Mean"]
        )
        self.glcm_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.glcm_table.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.glcm_table.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )

        glcm_layout.addWidget(self.glcm_table)

        self.glcm_info = self.create_info_label(
            "Load an image to calculate GLCM features."
        )
        glcm_layout.addWidget(self.glcm_info)

        layout.addWidget(lbp_box, 3)
        layout.addWidget(glcm_box, 4)
        return panel

    def create_gradient_info(self):

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        box = QGroupBox("GRADIENT / HOG INFORMATION")
        box_layout = QVBoxLayout(box)

        self.gradient_info = self.create_info_label(
            "Load an image to calculate gradient features."
        )
        box_layout.addWidget(self.gradient_info)

        layout.addWidget(box)
        return panel

    def create_segmentation_info(self):

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        box = QGroupBox("SEGMENTATION INFORMATION")
        box_layout = QVBoxLayout(box)

        self.seg_info = self.create_info_label(
            "Load an image and press RUN SEGMENTATION."
        )
        box_layout.addWidget(self.seg_info)

        layout.addWidget(box)
        return panel

    # -------------------- IMAGE PREVIEW --------------------

    def create_preview(self, heading, min_size=(250, 300)):

        container = QWidget()
        container.setStyleSheet(f"""
            background-color: {CARD};
            border-radius: 10px;
        """)

        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        title = QLabel(heading)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(f"""
            color: {PINK};
            font-weight: bold;
            font-size: 11pt;
            letter-spacing: 1px;
            padding: 7px;
        """)

        image_label = QLabel("No image loaded")
        image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        image_label.setMinimumSize(*min_size)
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

        return {"container": container, "image": image_label}

    # -------------------- TAB SWITCHING --------------------

    def change_information_panel(self, index):

        self.information_stack.setCurrentIndex(index)

        self.colour_hist_button.setVisible(index == 0)
        self.lbp_hist_button.setVisible(index == 1)
        self.glcm_button.setVisible(index == 1)
        self.gradient_button.setVisible(index == 2)
        self.seg_button.setVisible(index == 3)

        # Previews were scaled while hidden; redraw for the visible tab
        QTimer.singleShot(50, self.display_all_images)

    # -------------------- IMAGE LOADING --------------------

    def load_training_image(self):

        try:
            number = int(self.image_number.text())

            if number < 1 or number > len(self.train_df):
                raise ValueError

            image_name = self.train_df.iloc[number - 1, 0]
            label = self.train_df.iloc[number - 1, 1]

            image_path = os.path.join(
                "data", "raw", "oxford_iiit_pet", "images",
                str(image_name) + ".jpg"
            )

            image = cv2.imread(image_path)

            if image is None:
                raise FileNotFoundError(image_path)

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            self.set_image(image, f"Training image {number} | Label: {label}")

        except ValueError:
            QMessageBox.warning(
                self,
                "Invalid image number",
                f"Enter a number between 1 and {len(self.train_df)}."
            )

        except Exception as error:
            QMessageBox.critical(self, "Loading error", str(error))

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
                self, "Error", "Could not load the selected image."
            )
            return

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.set_image(image, os.path.basename(path))

    def set_image(self, image, name):

        self.original_image = image.copy()
        self.current_image = image.copy()
        self.image_name = name

        # Clear stale segmentation output
        self.seg_results = None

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

        self.current_image = np.clip(adjusted, 0, 255).astype(np.uint8)

    # -------------------- FEATURE CALCULATION --------------------

    def update_features(self):

        if self.original_image is None:
            return

        self.update_contrast()

        # Show the adjusted image straight away; descriptors follow
        self.display_all_images()

        self.token += 1
        worker = FeatureWorker(self.token, self.current_image.copy())
        worker.done.connect(self.on_features_ready)
        worker.failed.connect(self.on_features_failed)
        worker.finished.connect(lambda w=worker: self.workers.discard(w))

        self.workers.add(worker)
        worker.start()

        self.status_label.setText(
            f"Computing descriptors for: {self.image_name} ..."
        )

    def on_features_failed(self, token, message):

        if token != self.token:
            return

        self.status_label.setText("Descriptor calculation failed.")
        QMessageBox.critical(self, "Calculation error", message)

    def on_features_ready(self, token, results):

        # Ignore results of outdated requests (slider moved again)
        if token != self.token:
            return

        self.results = results

        self.display_all_images()
        self.update_colour_panel(results)
        self.update_texture_panels(results)
        self.update_gradient_panel(results)

        self.status_label.setText(
            f"Current image: {self.image_name}   |   "
            f"Image shape: {self.current_image.shape}   |   "
            f"Feature copy: {results['small_shape'][:2]}   |   "
            f"Contrast: {self.contrast_slider.value()}"
        )

    # -------------------- SEGMENTATION --------------------

    def run_segmentation(self):

        if not self.require_image():
            return

        if not self.seg_model_ready:
            QMessageBox.warning(
                self, "Model missing",
                "Segmentation checkpoint could not be loaded.\n"
                f"Expected at: {SEG_CHECKPOINT}"
            )
            return

        self.update_contrast()

        self.seg_token += 1
        worker = SegmentationWorker(
            self.seg_token, self.current_image.copy()
        )
        worker.done.connect(self.on_segmentation_ready)
        worker.failed.connect(self.on_segmentation_failed)
        worker.finished.connect(
            lambda w=worker: self.seg_workers.discard(w)
        )

        self.seg_workers.add(worker)
        worker.start()

        self.status_label.setText(
            f"Running segmentation for: {self.image_name} ..."
        )

    def on_segmentation_failed(self, token, message):

        if token != self.seg_token:
            return

        self.status_label.setText("Segmentation failed.")
        QMessageBox.critical(self, "Segmentation error", message)

    def on_segmentation_ready(self, token, results):

        if token != self.seg_token:
            return

        self.seg_results = results

        self.display_all_images()

        fractions = results["fractions"]
        lines = "\n".join(
            f"• {name}: {fractions[name] * 100:.2f}%"
            for name in SEG_CLASSES
        )

        self.seg_info.setText(
            "Segmentation class coverage:\n"
            f"{lines}\n\n"
            f"Mask shape: {results['mask'].shape}\n"
            f"Overlay blend: 55% image / 45% mask"
        )

        self.status_label.setText(
            f"Current image: {self.image_name}   |   Segmentation complete"
        )

    # -------------------- PANEL UPDATES --------------------

    def update_colour_panel(self, results):

        vector = results["colour_vector"]
        statistics = np.array(vector[:24]).reshape(4, 6)

        for row in range(4):
            for column in range(6):
                item = QTableWidgetItem(f"{statistics[row, column]:.3f}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.colour_table.setItem(row, column, item)

        self.colour_summary.setText(
            f"Total colour features: {len(vector)}\n"
            f"• Statistics: 24 (4 moments × 6 channels)\n"
            f"• Histograms: 64 (R, G, B, Hue × 16 bins)"
        )

    def update_texture_panels(self, results):

        lbp_map = results["lbp_map"]
        lbp_vector = results["lbp_vector"]

        self.lbp_info.setText(
            f"Uniform LBP feature count: {len(lbp_vector)}\n\n"
            f"LBP map shape: {lbp_map.shape}\n\n"
            f"Minimum label: {lbp_map.min()}   |   "
            f"Maximum label: {lbp_map.max()}\n\n"
            f"Histogram structure:\n"
            f"• Full-image histogram: 59 bins\n"
            f"• Four grid histograms: 59 bins each"
        )

        stats = results["glcm_stats"]
        rows = np.vstack([stats, stats.mean(axis=0)])

        for row in range(len(rows)):
            for column in range(5):
                item = QTableWidgetItem(f"{rows[row, column]:.4f}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

                if row == len(rows) - 1:
                    item.setForeground(Qt.GlobalColor.yellow)

                self.glcm_table.setItem(row, column, item)

        self.glcm_info.setText(
            f"GLCM feature count: {len(results['glcm_vector'])}\n"
            f"Distances: {GLCM_DISTANCES}   |   "
            f"Angles: {GLCM_ANGLES}\n"
            f"Gray levels: {GLCM_LEVELS}"
        )

    def update_gradient_panel(self, results):

        hists = results["cell_histograms"]
        hog = results["hog_vector"]
        pooled = results["pooled_vector"]

        cell_rows, cell_cols, _ = hists.shape
        block_rows = max(cell_rows - HOG_BLOCK + 1, 0)
        block_cols = max(cell_cols - HOG_BLOCK + 1, 0)

        magnitude = results["magnitude"]
        orientation = results["orientation"]

        # Dominant orientation = strongest bin of the summed cell histograms
        total_hist = hists.sum(axis=(0, 1))
        dominant = int(np.argmax(total_hist)) * (180 / HOG_BINS)

        self.gradient_info.setText(
            f"Processed image: {results['small_shape'][:2]}\n\n"
            f"Gradient magnitude:\n"
            f"• Mean: {magnitude.mean():.3f}   |   "
            f"Max: {magnitude.max():.3f}\n\n"
            f"Gradient orientation (unsigned, 0–180°):\n"
            f"• Mean: {orientation.mean():.1f}°\n"
            f"• Dominant bin: {dominant:.0f}°\n\n"
            f"HOG structure:\n"
            f"• Cell size: {HOG_CELL} × {HOG_CELL}   |   "
            f"Bins: {HOG_BINS}\n"
            f"• Cell grid: {cell_rows} × {cell_cols}\n"
            f"• Block grid: {block_rows} × {block_cols} "
            f"({HOG_BLOCK} × {HOG_BLOCK} cells, L2-Hys)\n\n"
            f"Feature vectors:\n"
            f"• Standard HOG: {len(hog)} features\n"
            f"• Pooled HOG ({HOG_POOL} × {HOG_POOL}): "
            f"{len(pooled)} features"
        )

    # -------------------- IMAGE DISPLAY --------------------

    def display_image(self, label, image):

        if image is None:
            return

        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        image = np.ascontiguousarray(image)

        height, width, channels = image.shape

        q_image = QImage(
            image.data, width, height, width * channels,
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

        # Colour tab
        self.display_image(self.original_preview["image"], self.original_image)
        self.display_image(self.adjusted_preview["image"], self.current_image)

        # Texture / gradient previews that start from the adjusted image
        self.display_image(
            self.lbp_original_preview["image"], self.original_image
        )
        self.display_image(
            self.grad_original_preview["image"], self.original_image
        )

        gray = cv2.cvtColor(self.current_image, cv2.COLOR_RGB2GRAY)
        self.display_image(self.glcm_gray_preview["image"], gray)

        quantised = ((gray.astype(np.int32) * GLCM_LEVELS) // 256)
        quantised = (quantised * (255 // (GLCM_LEVELS - 1))).astype(np.uint8)
        self.display_image(self.glcm_quant_preview["image"], quantised)

        # Segmentation tab
        self.display_image(
            self.seg_original_preview["image"], self.original_image
        )
        if self.seg_results is not None:
            self.display_image(
                self.seg_overlay_preview["image"],
                self.seg_results["overlay"]
            )

        if self.results is None:
            return

        self.display_image(
            self.lbp_map_preview["image"], self.results["lbp_map"] * 4
        )
        self.display_image(
            self.grad_magnitude_preview["image"],
            self.results["magnitude_image"]
        )
        self.display_image(
            self.grad_orientation_preview["image"],
            self.results["orientation_image"]
        )
        self.display_image(
            self.grad_hog_preview["image"], self.results["hog_glyphs"]
        )

    def resizeEvent(self, event):

        super().resizeEvent(event)

        if self.current_image is not None:
            QTimer.singleShot(50, self.display_all_images)

    # -------------------- POPUP HELPERS --------------------

    def make_plot_dialog(self, title, width, height, figsize):

        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.resize(width, height)
        dialog.setStyleSheet(f"background-color: {BG};")

        layout = QVBoxLayout(dialog)

        figure = Figure(figsize=figsize)
        figure.patch.set_facecolor(BG)

        canvas = FigureCanvas(figure)
        layout.addWidget(canvas)

        return dialog, figure

    @staticmethod
    def style_axis(axis, title, xlabel, ylabel):

        axis.set_facecolor(CARD)
        axis.set_title(title, color=TEXT)
        axis.set_xlabel(xlabel, color=TEXT)
        axis.set_ylabel(ylabel, color=TEXT)
        axis.tick_params(colors=MUTED)
        axis.grid(alpha=0.2)

        for spine in axis.spines.values():
            spine.set_color(BORDER)

    def require_image(self, need_results=False):

        if self.current_image is None:
            QMessageBox.information(self, "No image", "Load an image first.")
            return False

        if need_results and self.results is None:
            QMessageBox.information(
                self, "Please wait", "Descriptors are still being calculated."
            )
            return False

        return True

    # -------------------- COLOUR HISTOGRAMS --------------------

    def show_colour_histograms(self):

        if not self.require_image():
            return

        hsv = cv2.cvtColor(self.current_image, cv2.COLOR_RGB2HSV)

        channels = [
            self.current_image[:, :, 0],
            self.current_image[:, :, 1],
            self.current_image[:, :, 2],
            hsv[:, :, 0]
        ]

        names = ["Red", "Green", "Blue", "Hue"]
        colours = [PINK, TEAL, PURPLE, GOLD]

        dialog, figure = self.make_plot_dialog(
            "Colour Histograms", 950, 650, (10, 6)
        )

        for i in range(4):

            axis = figure.add_subplot(2, 2, i + 1)

            value_range = (0, 180) if i == 3 else (0, 256)

            histogram = np.histogram(
                channels[i], bins=16, range=value_range
            )[0]
            histogram = histogram / histogram.sum()

            axis.bar(range(16), histogram, color=colours[i], width=0.85)
            self.style_axis(axis, names[i], "Bin", "Normalized frequency")

        figure.tight_layout()
        dialog.exec()

    # -------------------- LBP HISTOGRAMS --------------------

    def show_lbp_histograms(self):

        if not self.require_image(need_results=True):
            return

        valid = self.results["lbp_map"][1:-1, 1:-1]

        regions = [valid]
        for row in np.array_split(valid, 2, axis=0):
            regions.extend(np.array_split(row, 2, axis=1))

        titles = [
            "Full Image", "Top Left", "Top Right",
            "Bottom Left", "Bottom Right"
        ]

        dialog, figure = self.make_plot_dialog(
            "LBP Histograms", 1100, 650, (12, 6)
        )

        for i, region in enumerate(regions):

            axis = figure.add_subplot(2, 3, i + 1)

            histogram = np.bincount(region.flatten(), minlength=59)
            histogram = histogram / histogram.sum()

            axis.bar(range(59), histogram, color=TEAL, width=0.85)
            self.style_axis(
                axis, titles[i], "LBP label", "Normalized frequency"
            )

        figure.tight_layout()
        dialog.exec()

    # -------------------- GLCM MATRICES --------------------

    def show_glcm_matrices(self):

        if not self.require_image(need_results=True):
            return

        total = len(self.results["glcms"])

        columns = 4
        rows = int(np.ceil(total / columns))

        dialog, figure = self.make_plot_dialog(
            "GLCM Matrices",
            1200,
            max(700, rows * 300),
            (12, rows * 3)
        )

        index = 0

        for distance in GLCM_DISTANCES:
            for angle in GLCM_ANGLES:

                axis = figure.add_subplot(rows, columns, index + 1)

                matrix = self.results["glcms"][index]
                shown = axis.imshow(
                    matrix,
                    cmap="magma",
                    origin="upper"
                )

                self.style_axis(
                    axis,
                    f"Distance {distance} | Angle {angle}°",
                    "Gray level (neighbour)",
                    "Gray level (reference)"
                )

                axis.grid(False)

                colour_bar = figure.colorbar(
                    shown, ax=axis, fraction=0.046
                )
                colour_bar.ax.tick_params(colors=MUTED)

                index += 1

        figure.tight_layout()
        dialog.exec()

    # -------------------- GRADIENT HISTOGRAMS --------------------

    def show_gradient_histograms(self):

        if not self.require_image(need_results=True):
            return

        hists = self.results["cell_histograms"]
        magnitude = self.results["magnitude"]

        dialog, figure = self.make_plot_dialog(
            "Gradient Histograms", 1100, 600, (12, 5.5)
        )

        # 1) Global orientation histogram (sum of all cell histograms)
        axis = figure.add_subplot(1, 3, 1)
        total = hists.sum(axis=(0, 1))
        total = total / total.sum() if total.sum() > 0 else total
        labels = [f"{int(b * 180 / HOG_BINS)}°" for b in range(HOG_BINS)]

        axis.bar(range(HOG_BINS), total, color=PURPLE, width=0.85)
        axis.set_xticks(range(HOG_BINS))
        axis.set_xticklabels(labels, rotation=45)
        self.style_axis(
            axis, "Orientation (magnitude-weighted)",
            "Orientation bin", "Normalized frequency"
        )

        # 2) Gradient magnitude distribution
        axis = figure.add_subplot(1, 3, 2)
        counts, edges = np.histogram(magnitude.flatten(), bins=32)
        counts = counts / counts.sum()

        axis.bar(
            edges[:-1], counts, width=np.diff(edges),
            align="edge", color=PINK
        )
        self.style_axis(
            axis, "Gradient magnitude", "Magnitude", "Normalized frequency"
        )

        # 3) Mean HOG cell histogram
        axis = figure.add_subplot(1, 3, 3)
        mean_cell = hists.mean(axis=(0, 1))

        axis.bar(range(HOG_BINS), mean_cell, color=GOLD, width=0.85)
        axis.set_xticks(range(HOG_BINS))
        axis.set_xticklabels(labels, rotation=45)
        self.style_axis(
            axis, "Mean cell histogram", "Orientation bin", "Mean magnitude"
        )

        figure.tight_layout()
        dialog.exec()


# -------------------- RUN APPLICATION --------------------

if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = VisionLab()
    window.showMaximized()

    sys.exit(app.exec())