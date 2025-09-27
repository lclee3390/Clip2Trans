import sys
from capture_area_gui import MainWindow
from PyQt5.QtWidgets import QApplication
from ocr_handler import preprocess3, ocr_image

if __name__ == "__main__":
    DEBUG = False
    
    if DEBUG:
        proc = preprocess3("test4.png", debug=True)   # 這裡可試著調 sat_max / val_min
        text = ocr_image(proc, psm=6)
        print("===== OCR Result =====")
        print(text)

    else:
        app = QApplication(sys.argv)
        # 把函式當 callback 傳給 GUI
        win = MainWindow(preprocess3, ocr_image)
        win.show()
        sys.exit(app.exec_())