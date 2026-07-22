from ultralytics import YOLO

def main():
    model = YOLO('yolov8s.pt') 

    results = model.train(
        data='yolo_dataset/data.yaml', 
        epochs=50,       
        imgsz=640,       
        batch=16, 
        workers=4,       
        project="MyCarDamage",
        name="custom_model_v1",
        device=0         
    )

if __name__ == '__main__':
    main()