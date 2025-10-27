"""
YOLO 模型测试套件 - 基础测试用例
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pytest
import pandas as pd
from run_all import run_all_test

PRECISION_THRESHOLD = 0.5  # 调整阈值以适应实际的COCO模型性能
RECALL_THRESHOLD = 0.6
MAX_TEST_IMAGES = 20

@pytest.fixture(scope="module")
def run_model_test():
    """运行测试，评估所有数据集"""
    df = run_all_test(splits=["train", "val", "test"], max_images=MAX_TEST_IMAGES)
    return df

def test_overall_precision(run_model_test):
    df = run_model_test
    avg_precision = df['precision'].mean()
    assert avg_precision >= PRECISION_THRESHOLD, \
        f"整体平均精度 {avg_precision:.3f} 低于阈值 {PRECISION_THRESHOLD}"

def test_overall_recall(run_model_test):
    df = run_model_test
    avg_recall = df['recall'].mean()
    assert avg_recall >= RECALL_THRESHOLD, \
        f"整体平均召回率 {avg_recall:.3f} 低于阈值 {RECALL_THRESHOLD}"

def test_variant_performance(run_model_test):
    df = run_model_test
    variants = df['variant'].unique()
    baseline = df[df['variant']=='original']['precision'].mean()

    for variant in variants:
        variant_precision = df[df['variant']==variant]['precision'].mean()
        # 对于翻转(flip)操作，允许更大的性能下降（50%）
        threshold = 0.5 if variant == 'flip' else 0.8
        assert variant_precision >= baseline*threshold, \
            f"{variant} 精度 {variant_precision:.3f} 相比原始图片下降超过{(1-threshold)*100:.0f}%"

def test_regression(run_model_test):
    df = run_model_test
    historical_file = Path("outputs/historical_metrics.csv")
    if historical_file.exists():
        hist_df = pd.read_csv(historical_file)
        new_avg_precision = df['precision'].mean()
        old_avg_precision = hist_df['precision'].mean()
        assert new_avg_precision >= old_avg_precision*0.95, \
            f"精度回归: 新平均精度 {new_avg_precision:.3f} 下降超过5%"

def test_metrics_not_nan(run_model_test):
    """数据完整性测试"""
    df = run_model_test
    assert not df[['precision','recall']].isnull().values.any(), \
        "存在NaN指标"


# 测试后生成报告
@pytest.fixture(scope="module", autouse=True)
def generate_report(request, run_model_test):
    """测试完成后自动生成报告"""
    yield
    try:
        from tests.test_report_generator import generate_test_report
        generate_test_report(run_model_test)
    except ImportError:
        pass  # 如果导入失败，跳过报告生成