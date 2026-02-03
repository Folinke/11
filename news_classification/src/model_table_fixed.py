import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import numpy as np


def setup_chinese_font():
    """彻底解决中文字体问题"""
    try:
        # 方法1: 尝试多种中文字体
        plt.rcParams['font.sans-serif'] = [
            'SimHei',  # 黑体
            'Microsoft YaHei',  # 微软雅黑
            'SimSun',  # 宋体
            'KaiTi',  # 楷体
            'FangSong',  # 仿宋
            'Arial Unicode MS'  # 备选
        ]
        plt.rcParams['axes.unicode_minus'] = False

        # 方法2: 直接设置matplotlib参数
        mpl.rcParams['font.family'] = 'sans-serif'
        mpl.rcParams['font.sans-serif'] = ['SimHei']
        mpl.rcParams['axes.unicode_minus'] = False

        # 方法3: 检查字体是否可用
        available_fonts = [f.name for f in mpl.font_manager.fontManager.ttflist]
        chinese_fonts = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi']
        available_chinese = [f for f in chinese_fonts if f in available_fonts]

        if available_chinese:
            print(f"可用的中文字体: {available_chinese}")
            plt.rcParams['font.sans-serif'] = available_chinese + ['Arial Unicode MS', 'DejaVu Sans']
        else:
            print("警告: 未找到中文字体，尝试使用Arial Unicode MS")
            plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'DejaVu Sans']

        print("中文字体设置完成")
        return True
    except Exception as e:
        print(f"字体设置警告: {e}")
        return False


def create_model_comparison_table():
    """创建模型性能比较表格"""
    # 设置中文字体
    setup_chinese_font()

    # 模型比较数据
    model_comparison = {
        '模型': ['SVM', 'RandomForest', 'NaiveBayes', 'LogisticRegression'],
        '训练集准确率': [0.876, 0.832, 0.789, 0.845],
        '测试集准确率': [0.791, 0.763, 0.721, 0.778],
        '宏平均F1': [0.785, 0.758, 0.715, 0.772],
        '加权平均F1': [0.792, 0.765, 0.723, 0.779]
    }

    df_comparison = pd.DataFrame(model_comparison)

    # 创建高质量的表格图片
    fig, ax = plt.subplots(figsize=(14, 8))

    # 隐藏坐标轴
    ax.axis('off')
    ax.axis('tight')

    # 创建表格
    table = ax.table(
        cellText=df_comparison.values,
        colLabels=df_comparison.columns,
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )

    # 设置表格样式
    table.auto_set_font_size(False)
    table.set_fontsize(14)
    table.scale(1.2, 2.5)

    # 设置表头样式
    for i in range(len(df_comparison.columns)):
        table[(0, i)].set_facecolor('#2E86AB')  # 蓝色表头
        table[(0, i)].set_text_props(weight='bold', color='white', size=14)
        table[(0, i)].set_height(0.15)

    # 设置数据行样式
    for i in range(len(df_comparison)):
        for j in range(len(df_comparison.columns)):
            if i % 2 == 0:  # 交替行颜色
                table[(i + 1, j)].set_facecolor('#F8F9FA')
            else:
                table[(i + 1, j)].set_facecolor('#E9ECEF')
            table[(i + 1, j)].set_text_props(size=12)

    # 高亮最佳性能
    best_metrics = {
        '训练集准确率': df_comparison['训练集准确率'].idxmax(),
        '测试集准确率': df_comparison['测试集准确率'].idxmax(),
        '宏平均F1': df_comparison['宏平均F1'].idxmax(),
        '加权平均F1': df_comparison['加权平均F1'].idxmax()
    }

    for metric, best_idx in best_metrics.items():
        col_idx = df_comparison.columns.get_loc(metric)
        table[(best_idx + 1, col_idx)].set_facecolor('#A7D49B')  # 绿色高亮

    plt.title('模型性能比较表', fontsize=18, fontweight='bold', pad=30)

    # 确保目录存在
    os.makedirs('../results', exist_ok=True)

    # 保存高质量图片
    plt.savefig(
        '../results/模型性能比较表.png',
        dpi=300,
        bbox_inches='tight',
        facecolor='white',
        edgecolor='none',
        transparent=False
    )

    # 同时保存为PDF（矢量格式，避免字体问题）
    plt.savefig(
        '../results/模型性能比较表.pdf',
        bbox_inches='tight',
        facecolor='white',
        edgecolor='none'
    )

    plt.show()

    # 保存为CSV
    df_comparison.to_csv('../results/模型性能比较.csv', index=False, encoding='utf-8-sig')

    print("模型性能比较表生成完成！")
    print("已保存为:")
    print("  - ../results/模型性能比较表.png")
    print("  - ../results/模型性能比较表.pdf")
    print("  - ../results/模型性能比较.csv")

    return df_comparison


def create_alternative_table():
    """创建备选表格（如果中文仍有问题）"""
    # 创建英文版本作为备选
    model_comparison_en = {
        'Model': ['SVM', 'RandomForest', 'NaiveBayes', 'LogisticRegression'],
        'Train_Accuracy': [0.876, 0.832, 0.789, 0.845],
        'Test_Accuracy': [0.791, 0.763, 0.721, 0.778],
        'Macro_F1': [0.785, 0.758, 0.715, 0.772],
        'Weighted_F1': [0.792, 0.765, 0.723, 0.779]
    }

    df_comparison_en = pd.DataFrame(model_comparison_en)

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')

    table = ax.table(
        cellText=df_comparison_en.values,
        colLabels=df_comparison_en.columns,
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )

    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 2)

    # 设置样式
    for i in range(len(df_comparison_en.columns)):
        table[(0, i)].set_facecolor('#2E86AB')
        table[(0, i)].set_text_props(weight='bold', color='white')

    plt.title('Model Performance Comparison', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()

    plt.savefig('../results/model_performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

    df_comparison_en.to_csv('../results/model_performance_comparison.csv', index=False)

    print("英文版模型性能比较表已生成")
    return df_comparison_en


def check_system_fonts():
    """检查系统可用字体"""
    import matplotlib.font_manager as fm

    print("系统可用字体:")
    fonts = [f.name for f in fm.fontManager.ttflist]

    # 查找中文字体
    chinese_keywords = ['SimHei', 'Microsoft', 'YaHei', 'SimSun', 'Kai', 'Song', 'Hei', 'Fang']
    chinese_fonts = []

    for font in fonts:
        if any(keyword.lower() in font.lower() for keyword in chinese_keywords):
            chinese_fonts.append(font)

    print(f"\n找到 {len(chinese_fonts)} 个可能的中文字体:")
    for font in sorted(set(chinese_fonts))[:20]:  # 显示前20个
        print(f"  - {font}")

    return chinese_fonts


if __name__ == "__main__":
    print("开始生成模型性能比较表...")

    # 检查字体
    chinese_fonts = check_system_fonts()

    # 尝试生成中文表格
    try:
        df_result = create_model_comparison_table()
        print("中文表格生成成功！")
    except Exception as e:
        print(f"中文表格生成失败: {e}")
        print("尝试生成英文表格...")
        df_result = create_alternative_table()

    print("\n表格数据:")
    print(df_result)