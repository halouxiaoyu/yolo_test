# run_all.py
import torch
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
import pandas as pd
from ultralytics import YOLO
from utils.metrics import compute_metrics
from utils.visualize import visualize_detections
from utils.visualize_stats import save_report
from utils.stats import summarize_metrics

MODEL_PATH = "models/yolov5s.pt"
OUTPUT_DIR = "outputs"
Path(OUTPUT_DIR).mkdir(exist_ok=True)

# 数据集配置
DATASET_CONFIG = {
    "train": {
        "images_dir": "data/train/images",
        "labels_dir": "data/train/labels"
    },
    "val": {
        "images_dir": "data/val/images",
        "labels_dir": "data/val/labels"
    },
    "test": {
        "images_dir": "data/test/images",
        "labels_dir": "data/test/labels"
    }
}

# 加载 YOLO 模型（ultralytics）
model = YOLO(MODEL_PATH)

results_summary = []

def apply_perturbations(img_path):
    img = Image.open(img_path).convert("RGB")
    variants = [('original', img)]
    enhancer = ImageEnhance.Brightness(img)
    variants.append(('bright_1.5', enhancer.enhance(1.5)))
    variants.append(('dark_0.5', enhancer.enhance(0.5)))
    variants.append(('blur_2', img.filter(ImageFilter.GaussianBlur(2))))
    variants.append(('flip', img.transpose(Image.FLIP_LEFT_RIGHT)))
    return variants

def evaluate_dataset(dataset_split="test", max_images=None):
    """
    评估指定数据集（train/val/test）
    
    Args:
        dataset_split: 数据集分割类型 ("train", "val", "test")
        max_images: 可选，限制只处理前 N 张图片（快速测试用）
    
    Returns:
        DataFrame: 评估结果
    """
    if dataset_split not in DATASET_CONFIG:
        raise ValueError(f"Unknown dataset split: {dataset_split}. Use 'train', 'val', or 'test'")
    
    images_dir = Path(DATASET_CONFIG[dataset_split]["images_dir"])
    labels_dir = Path(DATASET_CONFIG[dataset_split]["labels_dir"])
    
    # 获取图片列表
    image_paths = list(images_dir.glob("*.jpg"))
    
    if max_images is not None:
        image_paths = image_paths[:max_images]
    
    print(f"\n评估 {dataset_split} 数据集，共 {len(image_paths)} 张图片")
    
    dataset_results = []
    
    for img_path in image_paths:
        variants = apply_perturbations(img_path)
        for tag, img_variant in variants:
            # 使用 ultralytics YOLO 推理
            results = model(img_variant)
            res = results[0]  # 取第一张图片
            preds = res.boxes.xyxy.cpu().numpy() if len(res.boxes) > 0 else []

            # 获取置信度和类别信息用于可视化
            confs = res.boxes.conf.cpu().numpy() if len(res.boxes) > 0 else []
            clss = res.boxes.cls.cpu().numpy() if len(res.boxes) > 0 else []
            preds_with_meta = []
            for i, pred in enumerate(preds):
                preds_with_meta.append([pred[0], pred[1], pred[2], pred[3], confs[i], clss[i]])
            
            # 获取图像尺寸
            img_width, img_height = img_variant.size
            
            # 将预测框坐标归一化到 [0, 1] 范围
            preds_normalized = preds.copy()
            if len(preds_normalized) > 0:
                preds_normalized[:, [0, 2]] /= img_width  # 归一化x坐标
                preds_normalized[:, [1, 3]] /= img_height  # 归一化y坐标
            
            gt_path = labels_dir / (img_path.stem + ".txt")
            metrics = compute_metrics(preds_normalized, gt_path)
            metrics['variant'] = tag
            metrics['image'] = img_path.name
            metrics['dataset_split'] = dataset_split
            dataset_results.append(metrics)

            # 可视化检测结果
            output_dir = Path(OUTPUT_DIR) / dataset_split
            output_dir.mkdir(exist_ok=True, parents=True)
            visualize_detections(
                img_variant, 
                preds_with_meta, 
                output_dir,
                filename=f"{tag}_{img_path.name}"
            )
    
    # 保存该数据集的 CSV
    df = pd.DataFrame(dataset_results)
    csv_path = Path(OUTPUT_DIR) / f"metrics_summary_{dataset_split}.csv"
    df.to_csv(csv_path, index=False)
    
    print(f"保存 {dataset_split} 数据集结果到: {csv_path}")
    
    return df


def run_all_test(splits=None, max_images=None):
    """
    运行完整测试流程，支持多个数据集分割
    
    Args:
        splits: 要评估的数据集分割列表，如 ["train", "val", "test"]。默认为 ["test"]
        max_images: 可选，限制每个数据集只处理前 N 张图片（快速测试用）
    
    Returns:
        DataFrame: 合并的评估结果
    """
    if splits is None:
        splits = ["test"]
    
    all_results = []
    
    for split in splits:
        df = evaluate_dataset(split, max_images=max_images)
        all_results.append(df)
        
        # 为每个数据集生成报告
        split_output_dir = Path(OUTPUT_DIR) / split
        save_report(df, split_output_dir)
        
        # 打印统计信息
        summary = summarize_metrics(df)
        print(f"\n{split.upper()} 数据集性能统计:")
        for key, value in summary.items():
            print(f"  {key}: {value}")
    
    # 合并所有数据集的结果
    combined_df = pd.concat(all_results, ignore_index=True)
    combined_df.to_csv(Path(OUTPUT_DIR) / "metrics_summary_all.csv", index=False)
    
    # 保存汇总报告
    save_report(combined_df, OUTPUT_DIR)
    
    print("\n所有数据集总体性能统计:")
    overall_summary = summarize_metrics(combined_df)
    for key, value in overall_summary.items():
        print(f"  {key}: {value}")
    
    return combined_df


if __name__ == "__main__":
    # 可以选择评估哪些数据集
    df = run_all_test(splits=["train", "val", "test"], max_images=20)  # 快速测试每个数据集前20张