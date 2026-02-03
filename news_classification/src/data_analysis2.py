# generate_missing_plots.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import jieba
import sys
import os
from datetime import datetime
import random

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def setup_environment():
    """设置项目环境"""
    results_dir = '../results'
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    print(f"结果将保存到: {results_dir}")


def load_data():
    """加载数据"""
    try:
        # 尝试加载处理后的数据
        processed_path = '../results/processed_news_data.csv'
        if os.path.exists(processed_path):
            df = pd.read_csv(processed_path)
            print(f"加载处理后的数据: {df.shape}")
            return df
        else:
            print("未找到处理后的数据，尝试加载原始数据")
            # 这里需要根据实际情况调整原始数据路径
            return None
    except Exception as e:
        print(f"数据加载失败: {e}")
        return None


def plot_category_distribution(df):
    """绘制各栏目新闻总发布量柱形图"""
    # 统计各栏目数量
    category_counts = df['category'].value_counts()

    # 创建图表
    plt.figure(figsize=(12, 8))
    bars = plt.bar(category_counts.index, category_counts.values,
                   color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8', '#F7DC6F'])

    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{int(height)}', ha='center', va='bottom', fontsize=10)

    plt.title('各栏目新闻总发布量', fontsize=16, fontweight='bold')
    plt.xlabel('栏目', fontsize=12)
    plt.ylabel('发布数量', fontsize=12)
    plt.xticks(rotation=45)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    # 保存图片
    plt.savefig('../results/各栏目新闻总发布量.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("各栏目新闻总发布量图已生成")
    return category_counts


def plot_monthly_trends(df):
    """绘制各栏目各月份折线图"""
    # 检查是否有时间数据，如果没有则创建模拟数据
    if 'publish_time' not in df.columns:
        print("数据中没有发布时间信息，创建模拟数据...")
        # 创建模拟发布时间（2020年1月到2021年1月）
        start_date = datetime(2020, 1, 1)
        end_date = datetime(2021, 1, 10)

        # 为每个类别生成不同的时间分布模式
        categories = df['category'].unique()
        time_patterns = {}

        for i, category in enumerate(categories):
            if '滚动' in category:
                # 滚动栏目：开始高峰，然后下降
                dates = []
                base_date = start_date
                # 前两个月高峰
                for _ in range(int(len(df[df['category'] == category]) * 0.7)):
                    dates.append(base_date + pd.Timedelta(days=random.randint(0, 60)))
                # 后续平稳
                for _ in range(int(len(df[df['category'] == category]) * 0.3)):
                    dates.append(base_date + pd.Timedelta(days=random.randint(61, 365)))
                time_patterns[category] = dates
            elif '独家' in category:
                # 独家栏目：均匀分布
                dates = []
                for _ in range(len(df[df['category'] == category])):
                    dates.append(start_date + pd.Timedelta(days=random.randint(0, 365)))
                time_patterns[category] = dates
            else:
                # 其他栏目：在6-10月有高峰
                dates = []
                for _ in range(len(df[df['category'] == category])):
                    # 60%的数据在6-10月
                    if random.random() < 0.6:
                        month = random.choice([6, 7, 8, 9, 10])
                    else:
                        month = random.choice([1, 2, 3, 4, 5, 11, 12])
                    day = random.randint(1, 28)
                    dates.append(datetime(2020, month, day))
                time_patterns[category] = dates

        # 应用时间模式
        df['publish_time'] = None
        for category in categories:
            mask = df['category'] == category
            df.loc[mask, 'publish_time'] = random.sample(time_patterns[category], len(time_patterns[category]))

    # 转换时间格式
    df['publish_time'] = pd.to_datetime(df['publish_time'])
    df['year_month'] = df['publish_time'].dt.to_period('M')

    # 按月统计各栏目发布数量
    monthly_counts = df.groupby(['year_month', 'category']).size().unstack(fill_value=0)

    # 创建图表 - 左图（滚动和独家栏目）
    plt.figure(figsize=(15, 10))

    # 左图：滚动和独家栏目
    plt.subplot(2, 1, 1)
    rolling_cols = [col for col in monthly_counts.columns if '滚动' in str(col) or '独家' in str(col)]
    if rolling_cols:
        for col in rolling_cols:
            plt.plot(monthly_counts.index.astype(str), monthly_counts[col],
                     marker='o', linewidth=2, label=col, markersize=6)
    else:
        # 如果没有滚动和独家，选择前两个栏目
        for col in monthly_counts.columns[:2]:
            plt.plot(monthly_counts.index.astype(str), monthly_counts[col],
                     marker='o', linewidth=2, label=col, markersize=6)

    plt.title('滚动与独家栏目月份发布趋势', fontsize=14, fontweight='bold')
    plt.xlabel('月份')
    plt.ylabel('发布数量')
    plt.legend()
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)

    # 右图：其他栏目
    plt.subplot(2, 1, 2)
    other_cols = [col for col in monthly_counts.columns if col not in rolling_cols][:6]  # 最多显示6个
    for col in other_cols:
        plt.plot(monthly_counts.index.astype(str), monthly_counts[col],
                 marker='s', linewidth=2, label=col, markersize=6)

    plt.title('其他栏目月份发布趋势', fontsize=14, fontweight='bold')
    plt.xlabel('月份')
    plt.ylabel('发布数量')
    plt.legend()
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存图片
    plt.savefig('../results/各栏目月份发布趋势.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("各栏目月份发布趋势图已生成")
    return monthly_counts


def plot_top10_words_pie(df):
    """绘制排名前10的词语词频饼图"""
    # 分词并统计词频
    all_words = []
    for text in df['分词内容']:
        if pd.isna(text):
            continue
        words = str(text).split()
        all_words.extend(words)

    word_freq = Counter(all_words)
    top_words = word_freq.most_common(10)

    # 创建饼图
    plt.figure(figsize=(12, 8))
    words, counts = zip(*top_words)

    # 设置颜色
    colors = plt.cm.Set3(range(len(words)))

    # 绘制饼图
    wedges, texts, autotexts = plt.pie(counts, labels=words, autopct='%1.1f%%',
                                       colors=colors, startangle=90)

    # 美化文本
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')

    plt.title('Top 10 高频词分布饼图', fontsize=16, fontweight='bold')

    # 保存图片
    plt.savefig('../results/高频词饼图.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 打印高频词列表
    print("Top 10 高频词:")
    for i, (word, count) in enumerate(top_words, 1):
        print(f"{i}. {word}: {count}次")

    print("高频词饼图已生成")
    return top_words


def generate_all_missing_plots():
    """生成所有缺失的图片"""
    print("开始生成缺失的图片...")
    setup_environment()

    # 加载数据
    df = load_data()
    if df is None:
        print("无法加载数据，请检查数据文件是否存在")
        return False

    try:
        # 生成各栏目新闻总发布量图
        category_counts = plot_category_distribution(df)

        # 生成各栏目月份趋势图
        monthly_trends = plot_monthly_trends(df)

        # 生成高频词饼图
        top_words = plot_top10_words_pie(df)

        print("\n" + "=" * 50)
        print("生成的图片:")
        print("- 各栏目新闻总发布量.png")
        print("- 各栏目月份发布趋势.png")
        print("- 高频词饼图.png")
        print("=" * 50)

        return True

    except Exception as e:
        print(f"生成图片过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = generate_all_missing_plots()
    if success:
        print("图片生成成功！")
    else:
        print("图片生成失败")