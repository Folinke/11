import pandas as pd
import numpy as np
import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_environment, setup_plot_style


def analyze_data_distribution():
    """分析数据分布"""
    setup_environment(clean_results=False)
    setup_plot_style()  # 设置绘图样式

    try:
        # 加载处理后的数据
        df = pd.read_csv('../results/processed_news_data.csv')

        print("=" * 50)
        print("数据分布分析")
        print("=" * 50)

        # 各类别样本数量
        category_counts = df['category'].value_counts()
        print("\n各类别样本数量:")
        for category, count in category_counts.items():
            print(f"  {category}: {count}个样本")

        # 绘制类别分布图
        plt.figure(figsize=(12, 8))
        category_counts.plot(kind='bar')
        plt.title('新闻类别分布')
        plt.xlabel('类别')
        plt.ylabel('样本数量')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('../results/类别分布详细图.png', dpi=300, bbox_inches='tight')
        plt.close()  # 关闭图形

        # 分析文本长度
        df['文本长度'] = df['清洗内容'].str.len()
        print(f"\n文本长度统计:")
        print(f"  平均长度: {df['文本长度'].mean():.2f}字符")
        print(f"  最小长度: {df['文本长度'].min()}字符")
        print(f"  最大长度: {df['文本长度'].max()}字符")
        print(f"  长度标准差: {df['文本长度'].std():.2f}字符")

        # 绘制文本长度分布
        plt.figure(figsize=(10, 6))
        plt.hist(df['文本长度'], bins=50, alpha=0.7, color='skyblue')
        plt.title('新闻文本长度分布')
        plt.xlabel('文本长度（字符数）')
        plt.ylabel('频次')
        plt.axvline(df['文本长度'].mean(), color='red', linestyle='--', label=f'平均长度: {df["文本长度"].mean():.2f}')
        plt.legend()
        plt.tight_layout()
        plt.savefig('../results/文本长度分布.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 分析每个类别的平均文本长度
        avg_length_by_category = df.groupby('category')['文本长度'].mean().sort_values(ascending=False)
        print(f"\n各类别平均文本长度:")
        for category, avg_len in avg_length_by_category.items():
            print(f"  {category}: {avg_len:.2f}字符")

        # 绘制类别平均文本长度
        plt.figure(figsize=(12, 8))
        avg_length_by_category.plot(kind='bar', color='lightgreen')
        plt.title('各类别平均文本长度')
        plt.xlabel('类别')
        plt.ylabel('平均文本长度')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('../results/各类别平均文本长度.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 给出改进建议
        print("\n" + "=" * 50)
        print("改进建议")
        print("=" * 50)

        # 识别样本数量过少的类别
        rare_categories = category_counts[category_counts < 10].index.tolist()
        if rare_categories:
            print(f"1. 以下类别样本数量过少（少于10个），建议合并或收集更多数据:")
            for cat in rare_categories:
                print(f"   - {cat}: {category_counts[cat]}个样本")
        else:
            print("1. 所有类别都有足够的样本数量")

        # 识别样本数量较多的类别
        abundant_categories = category_counts[category_counts > 100].index.tolist()
        if abundant_categories:
            print(f"\n2. 以下类别样本数量较多，可以考虑进行数据增强:")
            for cat in abundant_categories:
                print(f"   - {cat}: {category_counts[cat]}个样本")

        # 文本长度建议
        print(f"\n3. 文本长度分析:")
        print(f"   - 平均文本长度: {df['文本长度'].mean():.2f}字符")
        if df['文本长度'].std() > 100:
            print(f"   - 文本长度差异较大（标准差: {df['文本长度'].std():.2f}），建议进行文本长度标准化")
        else:
            print(f"   - 文本长度相对均匀")

        print(f"\n4. 模型训练建议:")
        print(f"   - 使用类别权重处理不平衡数据")
        print(f"   - 考虑使用过采样技术（如SMOTE）")
        print(f"   - 对于样本极少的类别，可以考虑合并到相关类别中")

        return True

    except Exception as e:
        print(f"数据分析过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = analyze_data_distribution()
    if success:
        print("\n数据分析完成！")
    else:
        print("数据分析失败")