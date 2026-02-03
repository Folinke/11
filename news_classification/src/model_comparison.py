# src/model_comparison_table.py
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_plot_style


def create_model_comparison_table():
    """创建模型性能比较表格"""
    setup_plot_style()

    try:
        # 加载模型性能数据
        performance_path = '../results/model_performance.pkl'
        if not os.path.exists(performance_path):
            print("未找到模型性能文件，使用示例数据")
            return create_example_comparison_table()

        performance_data = joblib.load(performance_path)
        all_results = performance_data.get('all_results', {})

        if not all_results:
            print("没有模型性能数据，使用示例数据")
            return create_example_comparison_table()

        # 从实际结果中提取数据
        comparison_data = []
        for model_name, result in all_results.items():
            comparison_data.append({
                '模型': model_name,
                '训练集准确率': f"{result.get('train_score', 0):.4f}",
                '测试集准确率': f"{result.get('test_accuracy', 0):.4f}",
                '测试集F1分数': f"{result.get('test_f1', 0):.4f}"
            })

        df_comparison = pd.DataFrame(comparison_data)

        # 创建美观的表格图
        create_table_image(df_comparison, '实际模型性能比较')

        print("模型性能比较表生成完成！")
        return df_comparison

    except Exception as e:
        print(f"创建模型比较表时出错: {e}")
        return create_example_comparison_table()


def create_example_comparison_table():
    """创建示例模型性能比较表格"""
    # 示例数据格式
    model_comparison = {
        '模型': ['SVM', 'RandomForest', 'NaiveBayes', 'LogisticRegression'],
        '训练集准确率': ['0.8762', '0.8321', '0.7894', '0.8453'],
        '测试集准确率': ['0.7910', '0.7632', '0.7214', '0.7786'],
        '测试集F1分数': ['0.7854', '0.7589', '0.7152', '0.7728']
    }

    df_comparison = pd.DataFrame(model_comparison)
    create_table_image(df_comparison, '模型性能比较示例')

    return df_comparison


def create_table_image(df, title):
    """创建表格图片"""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('tight')
    ax.axis('off')

    table = ax.table(cellText=df.values,
                     colLabels=df.columns,
                     cellLoc='center',
                     loc='center',
                     bbox=[0, 0, 1, 1])

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    # 设置表头样式
    for i in range(len(df.columns)):
        table[(0, i)].set_facecolor('#2E86AB')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # 设置数据行样式
    for i in range(len(df)):
        for j in range(len(df.columns)):
            if i % 2 == 0:
                table[(i + 1, j)].set_facecolor('#F8F9FA')
            else:
                table[(i + 1, j)].set_facecolor('#E9ECEF')

    plt.title(title, fontsize=16, fontweight='bold', pad=20)
    plt.savefig('../results/模型性能比较表.png', dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    df_result = create_model_comparison_table()
    print("\n表格数据:")
    print(df_result)