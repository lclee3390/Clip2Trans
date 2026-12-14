import sys
from capture_area_gui import MainWindow
from PyQt5.QtWidgets import QApplication
from ocr_handler import preprocess, preprocess2, preprocess3, ocr_image, detect_subtitle_roi_path

if __name__ == "__main__":
    DEBUG = False
    
    if DEBUG:
        proc = preprocess("test4.png", debug=True)   # 這裡可試著調 sat_max / val_min
        text = ocr_image(proc, psm=6)
        print("===== OCR Result =====")
        print(text)

    else:
        app = QApplication(sys.argv)
        # 把函式當 callback 傳給 GUI
        preprocess_fns = {
            "標準": preprocess,
            "白/藍字幕": preprocess2,
            "遊戲模式": preprocess3,
        }
        win = MainWindow(preprocess_fns, ocr_image, detect_roi_fn=detect_subtitle_roi_path)
        win.show()
        sys.exit(app.exec_())
