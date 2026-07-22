from ultralytics import YOLO
import cv2

model = YOLO(r'C:\AI_learning\portfolio\car_Defection\runs\detect\MyCarDamage\custom_model_v1-3\weights\best.pt')

image_path = 'test.jpg' 

print("Нейросеть анализирует изображение...")

results = model(image_path)

for r in results:
    img_array = r.plot() 
    
    img_resized = cv2.resize(img_array, (800, 600))
    
    cv2.imshow('AI Prediction', img_resized)
    print("Нажми любую клавишу, чтобы закрыть окно...")
    cv2.waitKey(0)

cv2.destroyAllWindows()