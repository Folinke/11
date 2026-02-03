import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing import run_data_preprocessing
from src.feature_engineering import run_feature_engineering
from src.model_training import run_model_training
from src.news_predictor import run_prediction_demo
from src.data_analysis import analyze_data_distribution
from src.data_balancing import run_data_balancing
from src.error_analysis import analyze_classification_errors
from src.text_similarity import calculate_text_similarity


def main():
    print("=== 新闻文本分类系统（优化版） ===")

    try:
        # 步骤1: 数据预处理
        print("\n" + "=" * 50)
        print("步骤1: 数据预处理")
        print("=" * 50)
        if not run_data_preprocessing():
            print("数据预处理失败，程序终止")
            return

        # 步骤1.5: 数据分析
        print("\n" + "=" * 50)
        print("步骤1.5: 数据分析")
        print("=" * 50)
        analyze_data_distribution()

        # 步骤1.6: 数据平衡处理
        print("\n" + "=" * 50)
        print("步骤1.6: 数据平衡处理")
        print("=" * 50)
        print("数据平衡策略说明:")
        print("1. 使用温和的平衡策略，避免过度采样")
        print("2. 最小样本数: 30，最大样本数: 200")
        print("3. 不合并类别，保持原始类别结构")

        use_balanced_data = input("是否使用平衡后的数据？(y/n): ").lower().strip() == 'y'
        if use_balanced_data:
            if run_data_balancing():
                print("使用平衡后的数据")
            else:
                print("数据平衡失败，使用原始数据")
                use_balanced_data = False
        else:
            print("使用原始数据")

        # 步骤1.7: 文本相似度分析
        print("\n" + "=" * 50)
        print("步骤1.7: 文本相似度分析")
        print("=" * 50)
        calculate_text_similarity()

        # 步骤2: 特征工程
        print("\n" + "=" * 50)
        print("步骤2: 特征工程")
        print("=" * 50)
        if not run_feature_engineering():
            print("特征工程失败，程序终止")
            return

        # 步骤3: 模型训练
        print("\n" + "=" * 50)
        print("步骤3: 模型训练")
        print("=" * 50)
        if not run_model_training():
            print("模型训练失败，程序终止")
            return

        # 步骤4: 错误分析
        print("\n" + "=" * 50)
        print("步骤4: 错误分析")
        print("=" * 50)
        analyze_classification_errors()

        # 步骤5: 预测演示
        print("\n" + "=" * 50)
        print("步骤5: 预测演示")
        print("=" * 50)
        if not run_prediction_demo():
            print("预测演示失败")

        print("\n" + "=" * 50)
        print("新闻文本分类完成！")
        print("所有结果已保存到 results/ 目录")
        print("=" * 50)

        # 生成总结报告
        generate_summary_report()

    except Exception as e:
        print(f"程序执行出错: {e}")
        import traceback
        traceback.print_exc()


def generate_summary_report():
    """生成项目总结报告"""
    print("\n" + "=" * 50)
    print("项目总结报告")
    print("=" * 50)

    try:
        import joblib
        import pandas as pd

        # 读取模型性能
        performance_path = '../results/model_performance.pkl'
        if os.path.exists(performance_path):
            performance = joblib.load(performance_path)
            best_model = performance.get('best_model', '未知')
            accuracy = performance.get('accuracy', 0)

            print(f"最佳模型: {best_model}")
            print(f"测试集F1分数: {accuracy:.4f}")

        # 读取数据统计
        processed_path = '../results/processed_news_data.csv'
        if os.path.exists(processed_path):
            df = pd.read_csv(processed_path)
            print(f"总样本数: {len(df)}")
            print(f"类别数量: {df['category'].nunique()}")

            # 检查是否使用了平衡数据
            balanced_path = '../results/balanced_news_data.csv'
            if os.path.exists(balanced_path):
                balanced_df = pd.read_csv(balanced_path)
                print(f"平衡后样本数: {len(balanced_df)}")
                print("✓ 使用了数据平衡技术")
            else:
                print("✗ 未使用数据平衡")

        print("\n生成的文件:")
        results_dir = '../results'
        if os.path.exists(results_dir):
            files = os.listdir(results_dir)
            image_files = [f for f in files if f.endswith('.png')]
            data_files = [f for f in files if f.endswith('.csv')]
            model_files = [f for f in files if f.endswith('.pkl')]

            print(f"图表文件: {len(image_files)}个")
            print(f"数据文件: {len(data_files)}个")
            print(f"模型文件: {len(model_files)}个")

    except Exception as e:
        print(f"生成总结报告时出错: {e}")


if __name__ == "__main__":
    main()