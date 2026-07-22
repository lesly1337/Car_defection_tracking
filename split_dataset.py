import os
import shutil
import random

LABELS_DIR = 'labels'             # Папка, куда ты положил 4 папки из CVAT
IMAGES_ROOT = 'google-images'     # Папка с исходными подпапками картинок
OUTPUT_DIR = 'yolo_dataset'       # Итоговая чистая папка для обучения

for split in ['train', 'val', 'test']:
    os.makedirs(os.path.join(OUTPUT_DIR, 'images', split), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'labels', split), exist_ok=True)

print("Сканирую папки с картинками...")
image_map = {}
for root, dirs, files in os.walk(IMAGES_ROOT):
    for file in files:
        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
            base_name = os.path.splitext(file)[0]
            image_map[base_name] = os.path.join(root, file)

print("Сканирую папки с разметкой...")
label_paths = []
for root, dirs, files in os.walk(LABELS_DIR):
    for file in files:
        if file.endswith('.txt') and file != 'classes.txt':
            label_paths.append(os.path.join(root, file))

random.shuffle(label_paths)

train_count = int(len(label_paths) * 0.8)
val_count = int(len(label_paths) * 0.1)

print("Начинаю сопоставление и копирование...")
matched = 0
for i, label_path in enumerate(label_paths):
    file_name = os.path.basename(label_path)
    base_name = os.path.splitext(file_name)[0]
    
    # Если к txt файлу нашлась картинка
    if base_name in image_map:
        if i < train_count:
            split = 'train'
        elif i < train_count + val_count:
            split = 'val'
        else:
            split = 'test'
            
        # Копируем картинку
        shutil.copy(image_map[base_name], os.path.join(OUTPUT_DIR, 'images', split, os.path.basename(image_map[base_name])))
        # Копируем текстовый файл
        shutil.copy(label_path, os.path.join(OUTPUT_DIR, 'labels', split, file_name))
        
        matched += 1

# 4. Создаем конфигурационный файл
yaml_content = """train: ../train/images
val: ../val/images
test: ../test/images

nc: 3
names: ['dent', 'scratch', 'broken_glass']
"""
with open(os.path.join(OUTPUT_DIR, 'data.yaml'), 'w') as f:
    f.write(yaml_content)

print(f"Готово! Успешно сопоставлено: {matched} из {len(label_paths)} файлов.")
print(f"Итоговый датасет лежит в папке {OUTPUT_DIR}")