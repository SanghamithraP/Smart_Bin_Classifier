import os
import random
import shutil

# Paths
base_path = r'C:\Users\Sanghamithra\Downloads\trashnet dataset\dataset-resized'
output_path = r'C:\Users\Sanghamithra\Downloads\trashnet dataset\split_data'

# Split Ratios
train_ratio = 0.70
val_ratio = 0.15
test_ratio = 0.15

categories = [f for f in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, f))]

for category in categories:
    cat_path = os.path.join(base_path, category)
    # Getting only the original files
    images = [f for f in os.listdir(cat_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    # Shuffle to guarantee random splits
    random.shuffle(images)
    
    total = len(images)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    splits = {
        'train': images[:train_end],
        'val': images[train_end:val_end],
        'test': images[val_end:]
    }
    
    for split_name, split_images in splits.items():
        split_dir = os.path.join(output_path, split_name, category)
        os.makedirs(split_dir, exist_ok=True)
        
        for img in split_images:
            src = os.path.join(cat_path, img)
            dst = os.path.join(split_dir, img)
            shutil.copy(src, dst)

print("Dataset successfully split into pure Train, Val, and Test folders!")
