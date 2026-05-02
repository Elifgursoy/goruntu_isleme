import sys
import os
import cv2
import numpy as np

def safe_imread(path):
    try:
        # OpenCV imread Türkçe karakterli yollarda None döndürür, bu yüzden np.fromfile + cv2.imdecode kullanıyoruz.
        img_array = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    except Exception:
        return None

def safe_imwrite(path, img):
    try:
        # Türkçe karakterleri desteklemesi için imencode ile yazıyoruz
        ext = os.path.splitext(path)[1]
        is_success, im_buf_arr = cv2.imencode(ext, img)
        if is_success:
            im_buf_arr.tofile(path)
            return True
        return False
    except Exception:
        return False

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, 
    QVBoxLayout, QHBoxLayout, QTabWidget, QSlider, QSpinBox, 
    QMessageBox, QFileDialog, QToolBar, QAction, QListWidget, 
    QComboBox, QGroupBox, QSizePolicy, QDialog, QCheckBox, QDoubleSpinBox
)

# Gerçek modüller ilerleyen aşamalarda kodlanana kadar, PyQt arayüzünün çökmemesi
# ve butonların test edilebilmesi için sahte (dummy) modül yapısı hazırlıyoruz.
class DummyModule:
    def __getattr__(self, name):
        def wrapper(*args, **kwargs):
            raise NotImplementedError(f"'{name}' fonksiyonu henüz kodlanmadı. Sonraki aşamalarda (NumPy ile) eklenecek.")
        return wrapper

try:
    import preprocessing
except ImportError:
    preprocessing = DummyModule()

try:
    import geometry
except ImportError:
    geometry = DummyModule()

try:
    import enhancement
except ImportError:
    enhancement = DummyModule()

try:
    import filtering
except ImportError:
    filtering = DummyModule()

try:
    import analysis
except ImportError:
    analysis = DummyModule()

class BatchProcessDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Toplu İşlem (Batch) Yöneticisi")
        self.resize(500, 550)
        
        self.layout = QVBoxLayout(self)
        
        self.group_ops = QGroupBox("Uygulanacak Filtreleri Seçin ve Ayarlayın (Sırasıyla Uygulanır)")
        self.vbox_ops = QVBoxLayout()
        
        # 1. Gri Dönüşüm
        self.chk_gray = QCheckBox("Gri Dönüşüm (Grayscale)")
        self.vbox_ops.addWidget(self.chk_gray)
        
        # 2. Binary Dönüşüm
        h_bin = QHBoxLayout()
        self.chk_binary = QCheckBox("Binary Dönüşüm")
        self.spin_binary = QSpinBox()
        self.spin_binary.setRange(0, 255)
        self.spin_binary.setValue(128)
        h_bin.addWidget(self.chk_binary)
        h_bin.addWidget(QLabel("Eşik (0-255):"))
        h_bin.addWidget(self.spin_binary)
        h_bin.addStretch()
        self.vbox_ops.addLayout(h_bin)
        
        # 3. Histogram Germe
        self.chk_hist = QCheckBox("Histogram Germe (Stretching)")
        self.vbox_ops.addWidget(self.chk_hist)
        
        # 4. Kontrast Artır
        h_cont = QHBoxLayout()
        self.chk_contrast = QCheckBox("Kontrast Artır")
        self.spin_contrast = QDoubleSpinBox()
        self.spin_contrast.setRange(0.1, 5.0)
        self.spin_contrast.setSingleStep(0.1)
        self.spin_contrast.setValue(1.5)
        h_cont.addWidget(self.chk_contrast)
        h_cont.addWidget(QLabel("Çarpan (0.1x - 5.0x):"))
        h_cont.addWidget(self.spin_contrast)
        h_cont.addStretch()
        self.vbox_ops.addLayout(h_cont)
        
        # 5. Median Filtresi
        h_med = QHBoxLayout()
        self.chk_median = QCheckBox("Gürültü Temizle (Median)")
        self.combo_median = QComboBox()
        self.combo_median.addItems(["3", "5", "7", "9"])
        h_med.addWidget(self.chk_median)
        h_med.addWidget(QLabel("Kernel Boyutu (KxK):"))
        h_med.addWidget(self.combo_median)
        h_med.addStretch()
        self.vbox_ops.addLayout(h_med)
        
        # 6. Keskinleştirme
        h_unsharp = QHBoxLayout()
        self.chk_unsharp = QCheckBox("Keskinleştirme (Unsharp Masking)")
        self.spin_unsharp = QDoubleSpinBox()
        self.spin_unsharp.setRange(0.1, 5.0)
        self.spin_unsharp.setSingleStep(0.1)
        self.spin_unsharp.setValue(1.5)
        h_unsharp.addWidget(self.chk_unsharp)
        h_unsharp.addWidget(QLabel("Güç/Strength:"))
        h_unsharp.addWidget(self.spin_unsharp)
        h_unsharp.addStretch()
        self.vbox_ops.addLayout(h_unsharp)
        
        # 7. Kenar Çıkarma
        self.chk_prewitt = QCheckBox("Kenar Çıkarma (Prewitt Edge)")
        self.vbox_ops.addWidget(self.chk_prewitt)
        
        self.group_ops.setLayout(self.vbox_ops)
        self.layout.addWidget(self.group_ops)
        
        self.input_files = []
        self.output_folder = ""
        
        self.btn_in = QPushButton("1) İşlenecek Görüntüleri Seç (Birden fazla seçebilirsiniz)")
        self.btn_in.clicked.connect(self.select_in)
        self.lbl_in = QLabel("Görüntü seçilmedi")
        
        self.btn_out = QPushButton("2) Çıktı Klasörü Seç (Kaydedilecek Klasör)")
        self.btn_out.clicked.connect(self.select_out)
        self.lbl_out = QLabel("Seçilmedi")
        
        self.layout.addWidget(self.btn_in)
        self.layout.addWidget(self.lbl_in)
        self.layout.addWidget(self.btn_out)
        self.layout.addWidget(self.lbl_out)
        
        self.btn_start = QPushButton("Toplu İşlemi Başlat")
        self.btn_start.clicked.connect(self.accept)
        self.btn_start.setStyleSheet("background-color: #4a90e2; color: white; font-weight: bold; margin-top: 10px; padding: 10px;")
        self.layout.addWidget(self.btn_start)
        
    def select_in(self):
        files, _ = QFileDialog.getOpenFileNames(self, "İşlenecek Görüntüleri Seç", "", "Görüntü Dosyaları (*.png *.jpg *.jpeg *.bmp)")
        if files:
            self.input_files = files
            self.lbl_in.setText(f"{len(files)} adet görüntü seçildi")
            
    def select_out(self):
        folder = QFileDialog.getExistingDirectory(self, "Çıktı Klasörü Seç")
        if folder:
            self.output_folder = folder
            self.lbl_out.setText(folder)
            
    def get_operations(self):
        ops = []
        if self.chk_gray.isChecked(): ops.append((preprocessing.rgb_to_gray, []))
        if self.chk_binary.isChecked(): ops.append((preprocessing.gray_to_binary, [self.spin_binary.value()]))
        if self.chk_hist.isChecked(): ops.append((enhancement.histogram_stretching, []))
        if self.chk_contrast.isChecked(): ops.append((enhancement.contrast_enhancement, [self.spin_contrast.value()]))
        if self.chk_median.isChecked(): ops.append((filtering.median_filter, [int(self.combo_median.currentText())]))
        if self.chk_unsharp.isChecked(): ops.append((filtering.unsharp_mask, [self.spin_unsharp.value()]))
        if self.chk_prewitt.isChecked(): ops.append((analysis.prewitt_edge_detection, []))
        return ops

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Dijital Arşivci - Tarihi Belge ve Fotoğraf Restorasyonu")
        self.resize(1300, 850)

        self.original_image = None
        self.current_image = None
        # history yapısı: (islem_adi, fonksiyon, parametreler, onceki_durum_matrisi)
        self.history = []  

        self.setup_ui()

    def setup_ui(self):
        # Merkez Widget ve Ana Layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # Üst Kısım: Görüntü Panelleri ve Klasör Yapısı
        top_h_layout = QHBoxLayout()

        # Sol Panel (Orijinal)
        self.left_label = QLabel("Orijinal Görüntü\n(Henüz Yüklenmedi)")
        self.left_label.setAlignment(Qt.AlignCenter)
        self.left_label.setStyleSheet("border: 2px dashed #555555; border-radius: 8px; background-color: #2b2b2b; color: #aaaaaa; font-size: 14px;")
        self.left_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.left_label.setMinimumSize(450, 450)
        top_h_layout.addWidget(self.left_label, stretch=2)

        # Sağ Panel (İşlenmiş)
        self.right_label = QLabel("İşlenmiş Görüntü\n(Henüz Yüklenmedi)")
        self.right_label.setAlignment(Qt.AlignCenter)
        self.right_label.setStyleSheet("border: 2px dashed #555555; border-radius: 8px; background-color: #2b2b2b; color: #aaaaaa; font-size: 14px;")
        self.right_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.right_label.setMinimumSize(450, 450)
        top_h_layout.addWidget(self.right_label, stretch=2)

        # Sağ Ekstra: İşlem Sırası (Geçmiş ve Geri Alma)
        history_group = QGroupBox("İşlem Geçmişi")
        history_layout = QVBoxLayout()
        self.history_list = QListWidget()
        self.history_list.setToolTip("Geri almak istediğiniz aşamanın üzerine çift tıklayabilirsiniz.")
        self.history_list.itemDoubleClicked.connect(self.undo_operation_from_list)
        history_layout.addWidget(self.history_list)
        
        self.btn_undo = QPushButton("Son İşlemi Geri Al (Undo)")
        self.btn_undo.clicked.connect(self.undo_operation)
        history_layout.addWidget(self.btn_undo)
        
        history_group.setLayout(history_layout)
        top_h_layout.addWidget(history_group, stretch=1)

        main_layout.addLayout(top_h_layout)

        # Alt Kısım: Butonlar ve Sekmeler
        self.tabs = QTabWidget()
        self.tabs.setMaximumHeight(320)
        main_layout.addWidget(self.tabs)

        self.setup_tabs()
        self.setup_toolbar()

    def setup_toolbar(self):
        toolbar = QToolBar("Ana Araç Çubuğu")
        toolbar.setIconSize(toolbar.iconSize())
        self.addToolBar(toolbar)

        action_load = QAction("Görüntü Yükle", self)
        action_load.triggered.connect(self.load_image)
        toolbar.addAction(action_load)

        action_save = QAction("Kaydet", self)
        action_save.triggered.connect(self.save_image)
        toolbar.addAction(action_save)

        action_reset = QAction("Sıfırla (Reset)", self)
        action_reset.triggered.connect(self.reset_image)
        toolbar.addAction(action_reset)

        action_batch = QAction("Toplu İşlem (Batch)", self)
        action_batch.triggered.connect(self.batch_process)
        toolbar.addAction(action_batch)

    def setup_tabs(self):
        # ------------------------
        # 1. Ön İşleme Sekmesi
        # ------------------------
        tab1_widget = QWidget()
        t1_layout = QVBoxLayout(tab1_widget)
        
        btn_rgb_gray = QPushButton("Gri Dönüşüm (RGB to Gray)")
        btn_rgb_gray.clicked.connect(lambda: self.apply_operation("Gri Dönüşüm", preprocessing.rgb_to_gray))
        t1_layout.addWidget(btn_rgb_gray)

        h_bin_layout = QHBoxLayout()
        self.slider_binary = QSlider(Qt.Horizontal)
        self.slider_binary.setRange(0, 255); self.slider_binary.setValue(128)
        self.label_binary_val = QLabel("128")
        self.slider_binary.valueChanged.connect(lambda v: self.label_binary_val.setText(str(v)))
        btn_binary = QPushButton("Binary Dönüşüm")
        btn_binary.clicked.connect(lambda: self.apply_operation(f"Binary Dönüşüm (T:{self.slider_binary.value()})", preprocessing.gray_to_binary, self.slider_binary.value()))
        h_bin_layout.addWidget(QLabel("Eşik (Threshold):"))
        h_bin_layout.addWidget(self.slider_binary); h_bin_layout.addWidget(self.label_binary_val)
        h_bin_layout.addWidget(btn_binary)
        t1_layout.addLayout(h_bin_layout)

        btn_rgb_hsv = QPushButton("HSV Dönüşüm")
        btn_rgb_hsv.clicked.connect(lambda: self.apply_operation("HSV Dönüşüm", preprocessing.rgb_to_hsv))
        t1_layout.addWidget(btn_rgb_hsv)
        
        t1_layout.addStretch()
        self.tabs.addTab(tab1_widget, "Ön İşleme")

        # ------------------------
        # 2. Geometri Sekmesi
        # ------------------------
        tab2_widget = QWidget()
        t2_layout = QVBoxLayout(tab2_widget)

        # Döndür
        h_rot = QHBoxLayout()
        self.spin_angle = QSpinBox()
        self.spin_angle.setRange(-180, 180); self.spin_angle.setValue(45)
        btn_rotate = QPushButton("Döndür (Rotate)")
        btn_rotate.clicked.connect(lambda: self.apply_operation(f"Döndürme ({self.spin_angle.value()}°)", geometry.rotate_image, self.spin_angle.value()))
        h_rot.addWidget(QLabel("Döndürme Açısı (Derece):"))
        h_rot.addWidget(self.spin_angle); h_rot.addWidget(btn_rotate)
        t2_layout.addLayout(h_rot)

        # Kırpma
        h_crop = QHBoxLayout()
        self.spin_x = QSpinBox(); self.spin_x.setRange(0, 9999); self.spin_x.setPrefix("X: ")
        self.spin_y = QSpinBox(); self.spin_y.setRange(0, 9999); self.spin_y.setPrefix("Y: ")
        self.spin_w = QSpinBox(); self.spin_w.setRange(1, 9999); self.spin_w.setValue(200); self.spin_w.setPrefix("W: ")
        self.spin_h = QSpinBox(); self.spin_h.setRange(1, 9999); self.spin_h.setValue(200); self.spin_h.setPrefix("H: ")
        btn_crop = QPushButton("Kırp (Crop)")
        btn_crop.clicked.connect(lambda: self.apply_operation(f"Kırpma ({self.spin_x.value()},{self.spin_y.value()},{self.spin_w.value()},{self.spin_h.value()})", 
                                                              geometry.crop_image, self.spin_x.value(), self.spin_y.value(), self.spin_w.value(), self.spin_h.value()))
        for w in [self.spin_x, self.spin_y, self.spin_w, self.spin_h, btn_crop]: h_crop.addWidget(w)
        t2_layout.addLayout(h_crop)

        # Zoom
        h_zoom = QHBoxLayout()
        self.slider_zoom = QSlider(Qt.Horizontal)
        self.slider_zoom.setRange(1, 40) # 0.1x - 4.0x referans değerleri
        self.slider_zoom.setValue(10) # 1.0x (normal)
        self.label_zoom = QLabel("1.0x")
        self.slider_zoom.valueChanged.connect(lambda v: self.label_zoom.setText(f"{v/10.0}x"))
        btn_zoom = QPushButton("Yeniden Ölçeklendir (Zoom)")
        btn_zoom.clicked.connect(lambda: self.apply_operation(f"Zoom ({self.slider_zoom.value()/10.0}x)", geometry.zoom_image, self.slider_zoom.value()/10.0))
        h_zoom.addWidget(QLabel("Boyut Çarpanı (Ölçek):"))
        h_zoom.addWidget(self.slider_zoom); h_zoom.addWidget(self.label_zoom); h_zoom.addWidget(btn_zoom)
        t2_layout.addLayout(h_zoom)

        t2_layout.addStretch()
        self.tabs.addTab(tab2_widget, "Geometri")

        # ------------------------
        # 3. İyileştirme Sekmesi
        # ------------------------
        tab3_widget = QWidget()
        t3_layout = QVBoxLayout(tab3_widget)
        
        btn_hist_show = QPushButton("Histogram Analizini Göster (Matplotlib)")
        btn_hist_show.clicked.connect(lambda: enhancement.plot_histogram(self.current_image) if self.current_image is not None else QMessageBox.warning(self, "Hata", "Lütfen önce görüntü yükleyin!"))
        t3_layout.addWidget(btn_hist_show)
        
        btn_hist_stretch = QPushButton("Histogram Germe (Stretching)")
        btn_hist_stretch.clicked.connect(lambda: self.apply_operation("Histogram Germe", enhancement.histogram_stretching))
        t3_layout.addWidget(btn_hist_stretch)

        h_contrast = QHBoxLayout()
        self.slider_cont = QSlider(Qt.Horizontal); self.slider_cont.setRange(1, 30); self.slider_cont.setValue(10)
        self.label_cont = QLabel("1.0x")
        self.slider_cont.valueChanged.connect(lambda v: self.label_cont.setText(f"{v/10.0}x"))
        btn_contrast = QPushButton("Kontrast Artır")
        btn_contrast.clicked.connect(lambda: self.apply_operation(f"Kontrast Artırma ({self.slider_cont.value()/10.0}x)", enhancement.contrast_enhancement, self.slider_cont.value()/10.0))
        h_contrast.addWidget(QLabel("Kontrast Kat Sayısı:")); h_contrast.addWidget(self.slider_cont); h_contrast.addWidget(self.label_cont); h_contrast.addWidget(btn_contrast)
        t3_layout.addLayout(h_contrast)

        h_noise = QHBoxLayout()
        self.slider_noise = QSlider(Qt.Horizontal); self.slider_noise.setRange(1, 20); self.slider_noise.setValue(5)
        self.label_noise = QLabel("%5")
        self.slider_noise.valueChanged.connect(lambda v: self.label_noise.setText(f"%{v}"))
        btn_noise = QPushButton("Tuz / Biber Gürültüsü Ekle (Salt & Pepper)")
        btn_noise.clicked.connect(lambda: self.apply_operation(f"Gürültü Ekle (%{self.slider_noise.value()})", enhancement.add_salt_pepper_noise, self.slider_noise.value()))
        h_noise.addWidget(QLabel("Bozulma Miktarı:")); h_noise.addWidget(self.slider_noise); h_noise.addWidget(self.label_noise); h_noise.addWidget(btn_noise)
        t3_layout.addLayout(h_noise)

        btn_avg = QPushButton("Image Averaging (Ortalama / Gürültü Azaltma) - 2. Görüntüyü Seç")
        btn_avg.clicked.connect(self.do_image_averaging)
        t3_layout.addWidget(btn_avg)

        btn_add = QPushButton("Aritmetik İşlem: İki Görüntüyü Ekle (Harmanla) - 2. Görüntüyü Seç")
        btn_add.clicked.connect(self.do_image_addition)
        t3_layout.addWidget(btn_add)

        btn_div = QPushButton("Aritmetik İşlem: İki Görüntüyü Böl (Fark/Normalize) - 2. Görüntüyü Seç")
        btn_div.clicked.connect(self.do_image_division)
        t3_layout.addWidget(btn_div)

        t3_layout.addStretch()
        self.tabs.addTab(tab3_widget, "İyileştirme")

        # ------------------------
        # 4. Filtreleme Sekmesi
        # ------------------------
        tab4_widget = QWidget()
        t4_layout = QVBoxLayout(tab4_widget)

        h_mean = QHBoxLayout()
        self.combo_mean = QComboBox(); self.combo_mean.addItems(["3", "5", "7", "9"])
        btn_mean = QPushButton("Mean Filtre Uygula")
        btn_mean.clicked.connect(lambda: self.apply_operation(f"Mean Filtre ({self.combo_mean.currentText()}x{self.combo_mean.currentText()})", filtering.mean_filter, int(self.combo_mean.currentText())))
        h_mean.addWidget(QLabel("Kernel Boyutu (KxK):")); h_mean.addWidget(self.combo_mean); h_mean.addWidget(btn_mean)
        t4_layout.addLayout(h_mean)

        h_median = QHBoxLayout()
        self.combo_median = QComboBox(); self.combo_median.addItems(["3", "5", "7", "9"])
        btn_median = QPushButton("Median Filtre Uygula")
        btn_median.clicked.connect(lambda: self.apply_operation(f"Median Filtre ({self.combo_median.currentText()}x{self.combo_median.currentText()})", filtering.median_filter, int(self.combo_median.currentText())))
        h_median.addWidget(QLabel("Kernel Boyutu (KxK):")); h_median.addWidget(self.combo_median); h_median.addWidget(btn_median)
        t4_layout.addLayout(h_median)

        h_unsharp = QHBoxLayout()
        self.slider_unsharp = QSlider(Qt.Horizontal); self.slider_unsharp.setRange(5, 30); self.slider_unsharp.setValue(10)
        self.label_unsharp = QLabel("1.0")
        self.slider_unsharp.valueChanged.connect(lambda v: self.label_unsharp.setText(str(v/10.0)))
        btn_unsharp = QPushButton("Unsharp Masking (Keskinleştirme)")
        btn_unsharp.clicked.connect(lambda: self.apply_operation(f"Unsharp Masking ({self.slider_unsharp.value()/10.0})", filtering.unsharp_mask, self.slider_unsharp.value()/10.0))
        h_unsharp.addWidget(QLabel("Güç (Strength):")); h_unsharp.addWidget(self.slider_unsharp); h_unsharp.addWidget(self.label_unsharp); h_unsharp.addWidget(btn_unsharp)
        t4_layout.addLayout(h_unsharp)

        t4_layout.addStretch()
        self.tabs.addTab(tab4_widget, "Filtreleme")

        # ------------------------
        # 5. Analiz Sekmesi
        # ------------------------
        tab5_widget = QWidget()
        t5_layout = QVBoxLayout(tab5_widget)

        btn_prewitt = QPushButton("Prewitt Kenar Bulma (Edge Detection)")
        btn_prewitt.clicked.connect(lambda: self.apply_operation("Prewitt Kenar Çıkarma", analysis.prewitt_edge_detection))
        t5_layout.addWidget(btn_prewitt)

        # Morfoloji ortak kernel seçici
        h_kernel = QHBoxLayout()
        h_kernel.addWidget(QLabel("Morfolojik Hedef Kernel Boyutu:"))
        self.combo_morph = QComboBox()
        self.combo_morph.addItems(["3", "5"])
        h_kernel.addWidget(self.combo_morph)
        t5_layout.addLayout(h_kernel)

        btn_erosion = QPushButton("Erosion (Aşındırma)")
        btn_erosion.clicked.connect(lambda: self.apply_operation(f"Erosion Kernel: {self.combo_morph.currentText()}x{self.combo_morph.currentText()}", analysis.erosion, int(self.combo_morph.currentText())))
        t5_layout.addWidget(btn_erosion)

        btn_dilation = QPushButton("Dilation (Genişletme)")
        btn_dilation.clicked.connect(lambda: self.apply_operation(f"Dilation Kernel: {self.combo_morph.currentText()}x{self.combo_morph.currentText()}", analysis.dilation, int(self.combo_morph.currentText())))
        t5_layout.addWidget(btn_dilation)

        btn_opening = QPushButton("Opening (Açma İşlemi)")
        btn_opening.clicked.connect(lambda: self.apply_operation(f"Opening Kernel: {self.combo_morph.currentText()}x{self.combo_morph.currentText()}", analysis.opening, int(self.combo_morph.currentText())))
        t5_layout.addWidget(btn_opening)

        btn_closing = QPushButton("Closing (Kapatma İşlemi)")
        btn_closing.clicked.connect(lambda: self.apply_operation(f"Closing Kernel: {self.combo_morph.currentText()}x{self.combo_morph.currentText()}", analysis.closing, int(self.combo_morph.currentText())))
        t5_layout.addWidget(btn_closing)

        t5_layout.addStretch()
        self.tabs.addTab(tab5_widget, "Analiz")

    # ==========================
    # UYGULAMA MANTIK (LOGIC) FONKSİYONLARI 
    # ==========================

    def apply_operation(self, op_name, module_func, *args):
        if self.current_image is None:
            QMessageBox.warning(self, "Hata", "Lütfen önce bir görüntü yükleyin!")
            return
            
        try:
            # Geri alma (Undo) mekanizması için mevcut görüntüyü (kopya) bellekte sakla
            prev_state = self.current_image.copy()
            
            # Seçilen operasyonu mevcut görüntü üzerinde argümanlarıyla çağır
            result = module_func(self.current_image, *args)
            
            # Eger fonksiyon geriye degistirilen bir NumPy matrisi döndürdüyse listeye ekle
            if result is not None:
                self.history.append((op_name, module_func, args, prev_state))
                self.history_list.addItem(op_name)
                
                self.current_image = result
                self.update_image_display(self.current_image, self.right_label)
                
        except NotImplementedError as e:
            QMessageBox.information(self, "1. Aşama Bilgisi", str(e))
        except Exception as e:
            QMessageBox.critical(self, "Hata", f"İşlem sırasında beklenmeyen bir matris (boyut vb) hatası oluştu:\n{str(e)}")

    def undo_operation_from_list(self, item):
        # Listede çift tıklanan aşamaya geri döner
        row = self.history_list.row(item)
        self.restore_history_state(row)

    def undo_operation(self):
        # Son islemi geri alır
        if not self.history:
            return
        last_index = len(self.history) - 1
        self.restore_history_state(last_index)

    def restore_history_state(self, row_index):
        if row_index < 0 or row_index >= len(self.history):
            return
            
        # İstenen aşamanın kaydedilmiş orijinal matrisine dön
        prev_state = self.history[row_index][3]
        
        # Seçilen işlem dahil olmak üzere o andan sonraki "gelecek" geçmişi temizle
        self.history = self.history[:row_index]
        while self.history_list.count() > row_index:
            self.history_list.takeItem(row_index)
            
        self.current_image = prev_state.copy()
        self.update_image_display(self.current_image, self.right_label)

    def do_image_averaging(self):
        if self.current_image is None: 
            QMessageBox.warning(self, "Hata", "Lütfen önce ana (1.) görüntüyü yükleyin!")
            return
        
        file_name, _ = QFileDialog.getOpenFileName(self, "2. Görüntüyü Seç (Averaging)", "", "Görüntü Dosyaları (*.png *.jpg *.jpeg *.bmp)")
        if file_name:
            # OpenCV sadece okuma amaciyla serbest! (Türkçe yol uyumlu)
            img2 = safe_imread(file_name)
            if img2 is not None:
                self.apply_operation("Image Averaging (Ortalama Alma)", enhancement.image_averaging, img2)
            else:
                QMessageBox.warning(self, "Hata", "İkinci görüntü okunamadı!")

    def do_image_addition(self):
        if self.current_image is None: 
            QMessageBox.warning(self, "Hata", "Lütfen önce ana (1.) görüntüyü yükleyin!")
            return
        file_name, _ = QFileDialog.getOpenFileName(self, "2. Görüntüyü Seç (Ekleme)", "", "Görüntü Dosyaları (*.png *.jpg *.jpeg *.bmp)")
        if file_name:
            img2 = safe_imread(file_name)
            if img2 is not None:
                self.apply_operation("Görüntü Ekleme (Aritmetik)", geometry.add_images, img2)
            else:
                QMessageBox.warning(self, "Hata", "İkinci görüntü okunamadı!")

    def do_image_division(self):
        if self.current_image is None: 
            QMessageBox.warning(self, "Hata", "Lütfen önce ana (1.) görüntüyü yükleyin!")
            return
        file_name, _ = QFileDialog.getOpenFileName(self, "2. Görüntüyü Seç (Bölme)", "", "Görüntü Dosyaları (*.png *.jpg *.jpeg *.bmp)")
        if file_name:
            img2 = safe_imread(file_name)
            if img2 is not None:
                self.apply_operation("Görüntü Bölme (Aritmetik)", geometry.divide_images, img2)
            else:
                QMessageBox.warning(self, "Hata", "İkinci görüntü okunamadı!")

    def load_image(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Görüntü Seç", "", "Görüntü Dosyaları (*.png *.jpg *.jpeg *.bmp)")
        if file_name:
            # Opencv imread SERBEST Işığı altında okunuyor (Türkçe karakter destekli)
            self.original_image = safe_imread(file_name)
            if self.original_image is not None:
                self.current_image = self.original_image.copy()
                self.history.clear()
                self.history_list.clear()
                
                self.update_image_display(self.original_image, self.left_label)
                self.update_image_display(self.current_image, self.right_label)
            else:
                QMessageBox.warning(self, "Hata", "Görüntü okunamadı veya dosya bozuk!")

    def save_image(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Hata", "Kaydedilecek herhangi bir görüntü yok!")
            return
            
        file_name, _ = QFileDialog.getSaveFileName(self, "İşlenmiş Görüntüyü Kaydet", "islenmis_goruntu.jpg", "JPEG Images (*.jpg);;PNG Images (*.png);;BMP Images (*.bmp)")
        if file_name:
            # Opencv imwrite kısıtlamalara uyarak veri yazmak için kullanılıyor (Türkçe karakter destekli)
            safe_imwrite(file_name, self.current_image)
            QMessageBox.information(self, "Başarılı", f"Dosya başarıyla kaydedildi:\n{file_name}")

    def reset_image(self):
        # İşlemleri sıfırlayıp başa alma
        if self.original_image is not None:
            self.current_image = self.original_image.copy()
            self.history.clear()
            self.history_list.clear()
            self.update_image_display(self.current_image, self.right_label)

    def batch_process(self):
        """Kullanıcının seçtiği işlemleri içeren yeni Toplu İşlem penceresini açar"""
        dialog = BatchProcessDialog(self)
        if dialog.exec_():
            if not dialog.input_files or not dialog.output_folder:
                QMessageBox.warning(self, "Uyarı", "Lütfen hem işlenecek görüntüleri hem de kaydedilecek çıktı klasörünü seçin!")
                return
            
            ops = dialog.get_operations()
            if not ops:
                QMessageBox.warning(self, "Uyarı", "Hiçbir işlem/filtre seçmediniz!")
                return
                
            try:
                processed_count = 0
                last_processed_img = None
                
                for file_path in dialog.input_files:
                    filename = os.path.basename(file_path)
                    original_img = safe_imread(file_path)
                    if original_img is None: continue
                    
                    # Ana ekranda canlı (orijinal) göster
                    self.update_image_display(original_img, self.left_label)
                    QApplication.processEvents()

                    img = original_img.copy()
                    
                    # Seçilen işlemleri sırasıyla bu görüntüye uygula
                    for op_func, op_args in ops:
                        res = op_func(img, *op_args)
                        if res is not None:
                            img = res
                    
                    # Çıktı klasörüne kaydet
                    out_path = os.path.join(dialog.output_folder, filename)
                    safe_imwrite(out_path, img)
                    processed_count += 1
                    
                    last_processed_img = img
                    # İşlenmiş halini ana ekranda canlı (işlenmiş) göster
                    self.update_image_display(img, self.right_label)
                    QApplication.processEvents()
                        
                QMessageBox.information(self, "Başarılı", f"Toplu batch işlemi tamamlandı!\nBaşarıyla işlenen dosya sayısı: {processed_count}")
                
                # Kullanıcıya işlemin sonucunu (son dosya üzerinden) pop-up olarak göster
                if processed_count > 0 and last_processed_img is not None:
                    preview_dialog = QDialog(self)
                    preview_dialog.setWindowTitle("Örnek İşlem Sonucu (Son Fotoğraf)")
                    preview_dialog.resize(700, 700)
                    pv_layout = QVBoxLayout(preview_dialog)
                    
                    lbl_info = QLabel("Seçtiğiniz filtrelerin klasördeki fotoğraflara uygulanmış son hali (Örnek Önizleme):")
                    lbl_info.setStyleSheet("font-weight: bold; font-size: 14px;")
                    pv_layout.addWidget(lbl_info)
                    
                    lbl_preview = QLabel()
                    lbl_preview.setAlignment(Qt.AlignCenter)
                    lbl_preview.setStyleSheet("border: 2px solid #555555; background-color: #1e1e2e;")
                    self.update_image_display(last_processed_img, lbl_preview)
                    pv_layout.addWidget(lbl_preview, stretch=1)
                    
                    btn_ok = QPushButton("Kapat")
                    btn_ok.clicked.connect(preview_dialog.accept)
                    btn_ok.setStyleSheet("background-color: #4a90e2; padding: 10px; font-weight: bold;")
                    pv_layout.addWidget(btn_ok)
                    
                    preview_dialog.exec_()
                    
            except Exception as e:
                QMessageBox.critical(self, "Toplu İşlem Hatası", f"Toplu işlem başarısız oldu:\n{str(e)}")

    def update_image_display(self, img_array, label):
        """
        Matris Array'i QImage'e ve ardından QPixmap'e dönüştürerek ekranda orantılı biçimde gösterir.
        CV2'nin yasaklı cvtColor fonksiyonuna alternatif olarak NumPy'ın dilimlemesi kullanılmıştır.
        """
        if img_array is None: return
        
        # Olası float matris hatalarına karşı güvene alma
        if img_array.dtype != np.uint8:
            img_array = np.clip(img_array, 0, 255).astype(np.uint8)

        h, w = img_array.shape[:2]
        
        if len(img_array.shape) == 3:
            # OpenCV resmi BGR okur. Görüntülemek için RGB yapmalıyız.
            # cvtColor kullanmak yasak olduğu için array slicing yapılarak ters çevriliyor [::-1]
            rgb_img = img_array[:, :, ::-1].copy() 
            bytes_per_line = 3 * w
            q_img = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format_RGB888)
        else:
            # Gri ya da Binary Image
            bytes_per_line = w
            gr_img = np.ascontiguousarray(img_array)
            q_img = QImage(gr_img.data, w, h, bytes_per_line, QImage.Format_Grayscale8)
        
        pixmap = QPixmap.fromImage(q_img)
        # Ekran çerçevesine uygun ve en-boy oranı (aspect ratio) sabit kalacak şekilde ölçeklendir
        pixmap_scaled = pixmap.scaled(label.width(), label.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(pixmap_scaled)

    def resizeEvent(self, event):
        # Ekran boyutu değiştiğinde fotoğrafları güncel Label'a göre yeniden ölçekle
        if self.original_image is not None:
            self.update_image_display(self.original_image, self.left_label)
        if self.current_image is not None:
            self.update_image_display(self.current_image, self.right_label)
        super().resizeEvent(event)

MODERN_STYLE = """
QMainWindow, QDialog { background-color: #2b2b2b; }
QWidget { color: #e8e8e8; font-family: 'Segoe UI', Arial, sans-serif; font-size: 13px; }
QLabel { color: #e8e8e8; }
QGroupBox { border: 1px solid #555555; border-radius: 4px; margin-top: 1.5ex; font-weight: 500; color: #ffffff; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0 5px; left: 10px; }
QPushButton { background-color: #4b4d4f; border: 1px solid #555555; border-radius: 4px; padding: 6px 14px; color: #ffffff; }
QPushButton:hover { background-color: #5c5e60; border: 1px solid #777777; }
QPushButton:pressed { background-color: #3c3f41; }
QTabWidget::pane { border: 1px solid #555555; border-radius: 4px; background-color: #3c3f41; }
QTabBar::tab { background-color: #353535; color: #aaaaaa; padding: 6px 16px; border-top-left-radius: 4px; border-top-right-radius: 4px; margin-right: 2px; }
QTabBar::tab:selected { background-color: #3c3f41; color: #ffffff; border-bottom: 2px solid #4a90e2; }
QTabBar::tab:hover:!selected { background-color: #4b4d4f; color: #e8e8e8; }
QSlider::groove:horizontal { border: 1px solid #555555; height: 4px; background: #2b2b2b; border-radius: 2px; }
QSlider::handle:horizontal { background: #e8e8e8; border: 1px solid #aaaaaa; width: 12px; margin: -4px 0; border-radius: 6px; }
QSlider::handle:horizontal:hover { background: #ffffff; border: 1px solid #4a90e2; }
QListWidget { background-color: #3c3f41; border: 1px solid #555555; border-radius: 4px; padding: 4px; outline: none; }
QListWidget::item { padding: 6px; border-bottom: 1px solid #4b4d4f; }
QListWidget::item:selected { background-color: #4a90e2; color: #ffffff; }
QListWidget::item:hover:!selected { background-color: #4b4d4f; }
QSpinBox, QDoubleSpinBox, QComboBox { background-color: #4b4d4f; border: 1px solid #555555; border-radius: 3px; padding: 4px; color: #e8e8e8; }
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border: 1px solid #4a90e2; }
QComboBox QAbstractItemView { background-color: #3c3f41; color: #e8e8e8; selection-background-color: #4a90e2; selection-color: #ffffff; border: 1px solid #555555; }
QToolBar { background-color: #3c3f41; border-bottom: 1px solid #555555; spacing: 8px; padding: 4px; }
QToolButton { background-color: transparent; color: #e8e8e8; padding: 5px 10px; border-radius: 3px; }
QToolButton:hover { background-color: #4b4d4f; }
QCheckBox { spacing: 8px; font-size: 14px; }
QCheckBox::indicator { width: 18px; height: 18px; border: 1px solid #555555; border-radius: 4px; background-color: #3c3f41; }
QCheckBox::indicator:hover { border: 1px solid #4a90e2; }
QCheckBox::indicator:checked { background-color: #4a90e2; border: 1px solid #4a90e2; }
QMessageBox { background-color: #2b2b2b; }
QMessageBox QLabel { color: #e8e8e8; background-color: transparent; font-size: 13px; }
"""

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Koyu Temaya (Dark Mode) yakın modern OS stili Fusion
    app.setStyle("Fusion")
    app.setStyleSheet(MODERN_STYLE)
    
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())