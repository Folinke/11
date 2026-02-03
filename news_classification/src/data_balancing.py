# src/data_balancing.py
import pandas as pd
import numpy as np
from sklearn.utils import resample
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_environment


def balance_dataset():
    """平衡数据集，使用更温和的策略"""
    try:
        setup_environment(clean_results=False)

        processed_path = '../results/processed_news_data.csv'
        if not os.path.exists(processed_path):
            print(f"错误: 未找到处理后的数据文件 {processed_path}")
            print("请先运行数据预处理")
            return False

        df = pd.read_csv(processed_path)

        print("原始数据分布:")
        print(df['category'].value_counts())

        # 计算目标样本数 - 使用更温和的策略
        category_counts = df['category'].value_counts()

        # 设置合理的目标样本数范围
        target_min = 30  # 最小样本数
        target_max = 200  # 最大样本数

        balanced_dfs = []

        for category in df['category'].unique():
            category_df = df[df['category'] == category]
            current_count = len(category_df)

            if current_count < target_min:
                # 对小样本类别进行温和的过采样
                target_count = min(target_min * 2, target_max)
                oversampled = resample(category_df,
                                       replace=True,
                                       n_samples=target_count,
                                       random_state=42)
                balanced_dfs.append(oversampled)
                print(f"{category}: {current_count} -> {target_count} (温和过采样)")
            elif current_count > target_max:
                # 对大样本类别进行温和的欠采样
                undersampled = resample(category_df,
                                        replace=False,
                                        n_samples=target_max,
                                        random_state=42)
                balanced_dfs.append(undersampled)
                print(f"{category}: {current_count} -> {target_max} (温和欠采样)")
            else:
                # 保持原样
                balanced_dfs.append(category_df)
                print(f"{category}: {current_count} -> {current_count} (保持)")

        balanced_df = pd.concat(balanced_dfs, ignore_index=True)

        print(f"\n平衡后数据分布:")
        print(balanced_df['category'].value_counts())
        print(f"总样本数: {len(balanced_df)}")

        balanced_df.to_csv('../results/balanced_news_data.csv', index=False, encoding='utf-8-sig')

        print("数据平衡处理完成！")
        return True

    except Exception as e:
        print(f"数据平衡处理失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_data_balancing():
    """运行数据平衡处理流程"""
    print("开始数据平衡处理...")

    # 使用温和的平衡策略，不合并类别
    success = balance_dataset()

    return success


if __name__ == "__main__":
    run_data_balancing()