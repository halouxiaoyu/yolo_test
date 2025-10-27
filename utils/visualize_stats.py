import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def plot_variant_performance(df, output_dir):
    for metric in ['precision','recall']:
        plt.figure(figsize=(8,6))
        sns.lineplot(data=df, x='variant', y=metric, marker='o', ci='sd')
        plt.title(f'{metric.capitalize()} under different variants')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(Path(output_dir)/f"{metric}_variants.png")
        plt.close()

def plot_class_comparison(df, output_dir):
    if 'class_id' not in df.columns:
        return
    plt.figure(figsize=(10,6))
    sns.barplot(data=df, x='class_id', y='precision', hue='variant')
    plt.tight_layout()
    plt.savefig(Path(output_dir)/"precision_class_comparison.png")
    plt.close()

def save_report(df, output_dir):
    Path(output_dir).mkdir(exist_ok=True)
    plot_variant_performance(df, output_dir)
    plot_class_comparison(df, output_dir)