"""
专业测试报告生成器
"""
import pandas as pd
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns


def generate_test_report(df, output_dir="outputs"):
    """生成专业的测试报告"""
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 生成 HTML 报告
    html_report = generate_html_report(df, timestamp)
    with open(output_path / f"test_report_{timestamp}.html", "w") as f:
        f.write(html_report)
    
    # 生成 JSON 报告
    json_report = df.to_json(indent=2)
    with open(output_path / f"test_results_{timestamp}.json", "w") as f:
        f.write(json_report)
    
    # 生成可视化图表
    generate_visualizations(df, output_path, timestamp)
    
    print(f"✓ 测试报告已生成: {output_path}")


def generate_html_report(df, timestamp):
    """生成 HTML 测试报告"""
    
    # 统计信息
    total_tests = len(df)
    passed = len(df[(df['precision'] >= 0.5) & (df['recall'] >= 0.6)])
    failed = total_tests - passed
    
    avg_precision = df['precision'].mean()
    avg_recall = df['recall'].mean()
    
    # 变体统计
    variant_stats = df.groupby('variant').agg({
        'precision': ['mean', 'std'],
        'recall': ['mean', 'std']
    })
    
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>YOLO 模型测试报告 - {timestamp}</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            h1 {{ color: #2c3e50; }}
            .summary {{ background: #ecf0f1; padding: 20px; border-radius: 5px; }}
            .metric {{ display: inline-block; margin: 10px; padding: 10px; background: white; border-radius: 3px; }}
            table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
            th {{ background-color: #3498db; color: white; }}
            .pass {{ color: green; font-weight: bold; }}
            .fail {{ color: red; font-weight: bold; }}
        </style>
    </head>
    <body>
        <h1>YOLO 模型测试报告</h1>
        <p><strong>生成时间:</strong> {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
        
        <div class="summary">
            <h2>测试概览</h2>
            <div class="metric">
                <strong>总测试数:</strong> {total_tests}
            </div>
            <div class="metric">
                <strong>通过:</strong> <span class="pass">{passed}</span>
            </div>
            <div class="metric">
                <strong>失败:</strong> <span class="fail">{failed}</span>
            </div>
            <div class="metric">
                <strong>通过率:</strong> {passed/total_tests*100:.1f}%
            </div>
        </div>
        
        <h2>性能指标</h2>
        <div class="metric">
            <strong>平均精确率:</strong> {avg_precision:.3f}
        </div>
        <div class="metric">
            <strong>平均召回率:</strong> {avg_recall:.3f}
        </div>
        
        <h2>变体性能统计</h2>
        {variant_stats.to_html()}
        
        <h2>失败案例</h2>
        {get_failure_table(df)}
    </body>
    </html>
    """
    
    return html


def get_failure_table(df):
    """获取失败案例表格"""
    failures = df[(df['precision'] < 0.5) | (df['recall'] < 0.6)]
    
    if len(failures) == 0:
        return "<p>✓ 无失败案例</p>"
    
    table = "<table><tr><th>变体</th><th>图片</th><th>精确率</th><th>召回率</th></tr>"
    for _, row in failures.iterrows():
        table += f"<tr><td>{row['variant']}</td><td>{row['image']}</td>"
        table += f"<td>{row['precision']:.3f}</td><td>{row['recall']:.3f}</td></tr>"
    table += "</table>"
    
    return table


def generate_visualizations(df, output_path, timestamp):
    """生成可视化图表"""
    
    # 设置风格
    sns.set_style("whitegrid")
    
    # 1. 性能对比图
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    sns.boxplot(data=df, x='variant', y='precision', ax=axes[0])
    axes[0].set_title('Precision by Variant')
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.boxplot(data=df, x='variant', y='recall', ax=axes[1])
    axes[1].set_title('Recall by Variant')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_path / f"performance_comparison_{timestamp}.png", dpi=150)
    plt.close()
    
    # 2. Precision-Recall 散点图
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='precision', y='recall', hue='variant', s=100)
    plt.axvline(x=0.5, color='r', linestyle='--', label='Precision Threshold')
    plt.axhline(y=0.6, color='r', linestyle='--', label='Recall Threshold')
    plt.title('Precision vs Recall')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(output_path / f"precision_recall_{timestamp}.png", dpi=150)
    plt.close()
    
    print("✓ 可视化图表已生成")
