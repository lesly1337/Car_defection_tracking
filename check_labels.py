import cv2
import os

# Пути к готовому датасету
IMG_DIR = 'C:\\AI_learning\\portfolio\\car_Defection\\yolo_dataset\\images\\train'
LBL_DIR = 'C:\\AI_learning\\portfolio\\car_Defection\\yolo_dataset\\labels\\train'

classes = ['dent', 'scratch', 'broken_glass']
colors = [(0, 0, 255), (0, 255, 255), (255, 0, 0)] # BGR цвета для OpenCV

# Берем первые 20 картинок для проверки
images = os.listdir(IMG_DIR)[:20]

for img_name in images:
    img_path = os.path.join(IMG_DIR, img_name)
    lbl_path = os.path.join(LBL_DIR, img_name.replace(os.path.splitext(img_name)[1], '.txt'))
    
    img = cv2.imread(img_path)
    if img is None: continue
    
    h, w, _ = img.shape
    
    # Читаем разметку, если файл существует
    if os.path.exists(lbl_path):
        with open(lbl_path, 'r') as f:
            for line in f.readlines():
                data = line.strip().split()
                if len(data) == 5:
                    cls_id = int(data[0])
                    x_center, y_center, width, height = map(float, data[1:])
                    
                    # Денормализация (YOLO -> Пиксели)
                    x1 = int((x_center - width/2) * w)
                    y1 = int((y_center - height/2) * h)
                    x2 = int((x_center + width/2) * w)
                    y2 = int((y_center + height/2) * h)
                    
                    # Рисуем рамку и текст
                    cv2.rectangle(img, (x1, y1), (x2, y2), colors[cls_id], 2)
                    cv2.putText(img, classes[cls_id], (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colors[cls_id], 2)

    # Показываем картинку
    # Изменяем размер окна, чтобы влезало в экран
    img_resized = cv2.resize(img, (800, 600)) 
    cv2.imshow('YOLO Check', img_resized)
    
    print(f"Показана: {img_name}. Нажми Пробел для следующей картинки (Esc для выхода).")
    key = cv2.waitKey(0)
    if key == 27: # Esc
        break

cv2.destroyAllWindows()