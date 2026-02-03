# error_analysis_fixed.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import matplotlib as mpl
import os
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_plot_style


def setup_chinese_font():
    """彻底解决中文字体问题"""
    try:
        setup_plot_style()
        return True
    except Exception as e:
        print(f"字体设置警告: {e}")
        return False


def analyze_classification_errors():
    """分析分类错误样本"""
    try:
        # 设置中文字体
        chinese_supported = setup_chinese_font()

        # 检查必要的文件是否存在
        required_files = [
            '../results/features.pkl',
            '../results/label_encoder.pkl',
            '../results/best_news_classifier.pkl'
        ]

        for file_path in required_files:
            if not os.path.exists(file_path):
                print(f"错误: 缺少必要文件 {file_path}")
                print("请先运行模型训练流程")
                return None

        # 加载特征和预测结果
        import joblib
        feature_data = joblib.load('../results/features.pkl')
        label_encoder = joblib.load('../results/label_encoder.pkl')
        model = joblib.load('../results/best_news_classifier.pkl')

        X_test = feature_data['X_test']
        y_test = feature_data['y_test']

        # 预测
        y_pred = model.predict(X_test)

        # 计算混淆矩阵
        cm = confusion_matrix(y_test, y_pred)

        # 分析每个类别的错误率
        error_rates = []
        for i in range(len(label_encoder.classes_)):
            total = cm[i].sum()
            correct = cm[i, i]
            error_rate = (total - correct) / total if total > 0 else 0
            error_rates.append({
                '类别': label_encoder.classes_[i],
                '总样本数': total,
                '正确分类': correct,
                '错误分类': total - correct,
                '错误率': error_rate
            })

        error_df = pd.DataFrame(error_rates).sort_values('错误率', ascending=False)

        # 可视化错误率
        plt.figure(figsize=(12, 8))

        # 根据字体支持选择标签
        if chinese_supported:
            categories = error_df['类别']
            title = '各类别分类错误率'
            xlabel = '类别'
            ylabel = '错误率'
            filename = '分类错误率分析.png'
        else:
            # 使用英文标签
            categories = [f'Category_{i + 1}' for i in range(len(error_df))]
            title = 'Classification Error Rate by Category'
            xlabel = 'Category'
            ylabel = 'Error Rate'
            filename = 'classification_error_analysis.png'

            # 创建映射表
            category_mapping = dict(zip(error_df['类别'], categories))
            print("类别映射关系:")
            for chinese, english in category_mapping.items():
                print(f"  {chinese} -> {english}")

        # 创建条形图
        bars = plt.bar(range(len(error_df)), error_df['错误率'],
                       color='lightcoral', alpha=0.7)

        # 添加数值标签
        for i, bar in enumerate(bars):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                     f'{height:.3f}', ha='center', va='bottom', fontsize=9)

        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)

        # 设置x轴标签
        if chinese_supported:
            plt.xticks(range(len(error_df)), categories, rotation=45, ha='right')
        else:
            plt.xticks(range(len(error_df)), categories, rotation=45, ha='right')

        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()

        # 确保目录存在
        os.makedirs('../results', exist_ok=True)

        # 保存图片
        plt.savefig(f'../results/{filename}', dpi=300, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

        # 保存错误分析结果
        error_df.to_csv('../results/分类错误分析.csv', index=False, encoding='utf-8-sig')

        # 生成详细错误报告
        generate_error_report(error_df, cm, label_encoder, chinese_supported)

        print("分类错误分析完成！")
        return error_df

    except Exception as e:
        print(f"错误分析时出错: {e}")
        import traceback
        traceback.print_exc()
        return None


def generate_error_report(error_df, cm, label_encoder, chinese_supported):
    """生成详细的错误分析报告"""
    try:
        # 创建详细报告
        report_data = []

        for i in range(len(label_encoder.classes_)):
            true_label = label_encoder.classes_[i]
            row_data = {
                '真实类别': true_label,
                '总样本数': cm[i].sum(),
                '正确分类': cm[i, i],
                '错误分类': cm[i].sum() - cm[i, i],
                '错误率': (cm[i].sum() - cm[i, i]) / cm[i].sum() if cm[i].sum() > 0 else 0
            }

            # 添加被错误分类到每个类别的数量
            for j in range(len(label_encoder.classes_)):
                if i != j and cm[i, j] > 0:
                    predicted_label = label_encoder.classes_[j]
                    row_data[f'误分为_{predicted_label}'] = cm[i, j]

            report_data.append(row_data)

        # 创建DataFrame
        report_df = pd.DataFrame(report_data)

        # 保存详细报告
        if chinese_supported:
            report_filename = '详细错误分析报告.csv'
        else:
            report_filename = 'detailed_error_analysis_report.csv'

        report_df.to_csv(f'../results/{report_filename}', index=False, encoding='utf-8-sig')

        # 创建错误分类热力图
        plt.figure(figsize=(14, 10))

        # 创建标准化错误矩阵（排除对角线）
        error_matrix = cm.astype(float)
        np.fill_diagonal(error_matrix, 0)  # 将对角线设为0，只显示错误

        # 创建热力图
        if chinese_supported:
            labels = label_encoder.classes_
            title = '错误分类热力图'
            xlabel = '预测类别'
            ylabel = '真实类别'
            filename = '错误分类热力图.png'
        else:
            labels = [f'Cat_{i + 1}' for i in range(len(label_encoder.classes_))]
            title = 'Misclassification Heatmap'
            xlabel = 'Predicted Category'
            ylabel = 'True Category'
            filename = 'misclassification_heatmap.png'

        sns.heatmap(error_matrix, annot=True, fmt='.0f', cmap='Reds',
                    xticklabels=labels, yticklabels=labels)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.tight_layout()
        plt.savefig(f'../results/{filename}', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"详细错误报告已生成: {report_filename}")
        print(f"错误分类热力图已生成: {filename}")

    except Exception as e:
        print(f"生成错误报告时出错: {e}")


if __name__ == "__main__":
    print("开始分类错误分析...")

    # 首先尝试中文版本
    result = analyze_classification_errors()

    if result is not None:
        print("\n错误分析完成！生成的文件:")
        print("- 分类错误率分析.png / classification_error_analysis.png")
        print("- 分类错误分析.csv")
        print("- 详细错误分析报告.csv")
        print("- 错误分类热力图.png")
    else:
        print("错误分析失败")