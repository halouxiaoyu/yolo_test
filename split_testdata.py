import random
from pathlib import Path
import shutil

BASE_DIR = Path("data")
IMG_DIR = BASE_DIR/"test_images"
LABEL_DIR = BASE_DIR/"labels"

TRAIN_DIR = BASE_DIR/"train"
VAL_DIR   = BASE_DIR/"val"
TEST_DIR  = BASE_DIR/"test"

for d in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    (d/"images").mkdir(parents=True, exist_ok=True)
    (d/"labels").mkdir(parents=True, exist_ok=True)

images = list(IMG_DIR.glob("*.jpg"))
random.shuffle(images)

total = len(images)
train_end = int(0.8*total)
val_end   = int(0.9*total)

splits = {
    TRAIN_DIR: images[:train_end],
    VAL_DIR: images[train_end:val_end],
    TEST_DIR: images[val_end:]
}

for split_dir, img_list in splits.items():
    for img_path in img_list:
        label_path = LABEL_DIR/(img_path.stem+".txt")
        shutil.copy(img_path, split_dir/"images"/img_path.name)
        if label_path.exists():
            shutil.copy(label_path, split_dir/"labels"/label_path.name)

print("划分完成！")