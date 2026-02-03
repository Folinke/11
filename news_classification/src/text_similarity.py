# text_similarity.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_environment, setup_plot_style


def setup_chinese_font():
    """设置中文字体"""
    try:
        setup_plot_style()
        return True
    except Exception as e:
        print(f"字体设置警告: {e}")
        return False


def calculate_text_similarity():
    """计算栏目间的文本相似度"""
    try:
        # 设置环境和字体
        setup_environment(clean_results=False)
        chinese_supported = setup_chinese_font()

        # 加载数据 - 优先使用合并后的数据
        merged_path = '../results/merged_news_data.csv'
        processed_path = '../results/processed_news_data.csv'

        if os.path.exists(merged_path):
            df = pd.read_csv(merged_path)
            print("使用合并后的数据进行相似度分析")
        elif os.path.exists(processed_path):
            df = pd.read_csv(processed_path)
            print("使用原始数据进行相似度分析")
        else:
            print("错误: 未找到数据文件")
            return None

        # 获取所有栏目
        all_categories = df['category'].unique()
        print(f"所有栏目: {list(all_categories)}")

        # 进行所有栏目的两两对比
        print("进行栏目间的文本相似度分析...")

        # 使用TF-IDF计算相似度
        vectorizer = TfidfVectorizer(max_features=1000)
        all_texts = df['分词内容'].fillna('').tolist()
        tfidf_matrix = vectorizer.fit_transform(all_texts)

        # 计算相似度矩阵
        similarity_matrix = cosine_similarity(tfidf_matrix)

        # 分析栏目间的平均相似度
        results = []

        # 进行所有栏目的两两对比
        for i, cat1 in enumerate(all_categories):
            for j, cat2 in enumerate(all_categories):
                if i < j:  # 避免重复和自比较
                    cat1_indices = df[df['category'] == cat1].index
                    cat2_indices = df[df['category'] == cat2].index

                    similarities = []
                    for idx1 in cat1_indices:
                        for idx2 in cat2_indices:
                            similarities.append(similarity_matrix[idx1, idx2])

                    if similarities:
                        avg_similarity = np.mean(similarities)
                        results.append({
                            '栏目A': cat1,
                            '栏目B': cat2,
                            '平均相似度': avg_similarity,
                            '样本数量': len(similarities)
                        })

        if not results:
            print("没有找到可比较的栏目对")
            return None

        # 创建结果DataFrame
        similarity_df = pd.DataFrame(results)

        # 可视化相似度热力图
        if len(all_categories) > 1:
            # 创建对称的相似度矩阵
            categories = sorted(all_categories)
            n_categories = len(categories)
            similarity_matrix_full = np.zeros((n_categories, n_categories))

            # 填充相似度矩阵
            category_to_index = {cat: idx for idx, cat in enumerate(categories)}
            for _, row in similarity_df.iterrows():
                i = category_to_index[row['栏目A']]
                j = category_to_index[row['栏目B']]
                similarity_matrix_full[i, j] = row['平均相似度']
                similarity_matrix_full[j, i] = row['平均相似度']  # 对称

            # 对角线设为1（自相似度）
            np.fill_diagonal(similarity_matrix_full, 1.0)

            # 创建热力图
            plt.figure(figsize=(12, 10))
            sns.heatmap(similarity_matrix_full,
                        annot=True,
                        fmt='.3f',
                        cmap='YlOrRd',
                        xticklabels=categories,
                        yticklabels=categories,
                        square=True)

            if chinese_supported:
                plt.title('栏目间文本相似度热力图', fontsize=16, fontweight='bold')
                plt.xlabel('栏目', fontsize=12)
                plt.ylabel('栏目', fontsize=12)
            else:
                plt.title('Text Similarity Heatmap', fontsize=16, fontweight='bold')
                plt.xlabel('Category', fontsize=12)
                plt.ylabel('Category', fontsize=12)

            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            plt.tight_layout()

            # 保存图片
            plt.savefig('../results/文本相似度热力图.png', dpi=300, bbox_inches='tight')
            plt.close()

            print("文本相似度热力图已生成")
        else:
            print("栏目数量不足，无法生成热力图")

        # 保存相似度结果
        similarity_df = similarity_df.sort_values('平均相似度', ascending=False)
        similarity_df.to_csv('../results/文本相似度分析.csv', index=False, encoding='utf-8-sig')

        # 打印相似度最高的栏目对
        print("\n相似度最高的栏目对:")
        top_similar = similarity_df.head(5)
        for _, row in top_similar.iterrows():
            print(f"  {row['栏目A']} - {row['栏目B']}: {row['平均相似度']:.4f}")

        # 打印相似度最低的栏目对
        print("\n相似度最低的栏目对:")
        bottom_similar = similarity_df.tail(5)
        for _, row in bottom_similar.iterrows():
            print(f"  {row['栏目A']} - {row['栏目B']}: {row['平均相似度']:.4f}")

        # 生成相似度分布图
        plt.figure(figsize=(10, 6))
        plt.hist(similarity_df['平均相似度'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')

        if chinese_supported:
            plt.title('栏目相似度分布')
            plt.xlabel('相似度')
        else:
            plt.title('Category Similarity Distribution')
            plt.xlabel('Similarity')

        plt.ylabel('频次')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('../results/栏目相似度分布.png', dpi=300, bbox_inches='tight')
        plt.close()

        print("文本相似度分析完成！")
        return similarity_df

    except Exception as e:
        print(f"文本相似度分析过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return None


def analyze_similar_categories(similarity_df, threshold=0.5):
    """分析相似度较高的栏目"""
    if similarity_df is None:
        return

    high_similarity = similarity_df[similarity_df['平均相似度'] > threshold]

    if not high_similarity.empty:
        print(f"\n相似度高于{threshold}的栏目对:")
        for _, row in high_similarity.iterrows():
            print(f"  {row['栏目A']} - {row['栏目B']}: {row['平均相似度']:.4f}")

        # 建议合并相似度高的栏目
        print("\n建议:")
        print("  相似度高的栏目可能内容重复，可以考虑合并或重新定义分类标准")
    else:
        print(f"\n没有找到相似度高于{threshold}的栏目对")


if __name__ == "__main__":
    print("开始文本相似度分析...")
    result_df = calculate_text_similarity()

    if result_df is not None:
        analyze_similar_categories(result_df)
        print("\n文本相似度分析完成！生成的文件:")
        print("- 文本相似度热力图.png")
        print("- 文本相似度分析.csv")
        print("- 栏目相似度分布.png")
    else:
        print("文本相似度分析失败")