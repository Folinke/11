import pandas as pd
import numpy as np
import sys
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import save_result, setup_environment


class FeatureEngineer:
    def __init__(self):
        self.tfidf_vectorizer = None
        self.label_encoder = None

    def load_processed_data(self):
        """加载预处理后的数据"""
        # 优先使用原始数据，只在需要时使用平衡数据
        processed_data_path = '../results/processed_news_data.csv'
        if not os.path.exists(processed_data_path):
            print(f"错误: 未找到处理后的数据文件 {processed_data_path}")
            print("请先运行 data_preprocessing.py 进行数据预处理")
            return None

        df = pd.read_csv(processed_data_path)
        print("使用原始处理后的数据")

        print(f"加载处理后的数据形状: {df.shape}")
        return df

    def encode_labels(self, df):
        """标签编码"""
        self.label_encoder = LabelEncoder()
        df['label_encoded'] = self.label_encoder.fit_transform(df['category'])

        print("标签编码完成!")
        label_mapping = dict(zip(
            self.label_encoder.classes_,
            range(len(self.label_encoder.classes_))
        ))
        print(f"标签映射: {label_mapping}")

        return df

    def tfidf_vectorization(self, df):
        """优化的TF-IDF向量化"""
        # 根据数据量动态调整参数
        n_samples = len(df)
        max_features = min(2000, n_samples * 2)  # 适当增加特征维度

        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=2,  # 忽略出现次数少于2次的词
            max_df=0.9,  # 提高阈值，保留更多常见词
            ngram_range=(1, 2),  # 使用一元和二元语法
            stop_words=None,  # 已经在预处理中处理过停用词
            sublinear_tf=True  # 使用子线性TF缩放
        )

        tfidf_features = self.tfidf_vectorizer.fit_transform(df['分词内容'])
        print(f"TF-IDF特征形状: {tfidf_features.shape}")
        print(f"词汇表大小: {len(self.tfidf_vectorizer.vocabulary_)}")

        return tfidf_features

    def split_dataset(self, df, features, test_size=0.2):
        """划分数据集"""
        X_train, X_test, y_train, y_test = train_test_split(
            features,
            df['label_encoded'],
            test_size=test_size,
            random_state=42,
            stratify=df['label_encoded']  # 分层抽样
        )

        print(f"训练集形状: {X_train.shape}")
        print(f"测试集形状: {X_test.shape}")

        return X_train, X_test, y_train, y_test

    def save_features(self, X_train, X_test, y_train, y_test):
        """保存特征数据"""
        import joblib
        feature_data = {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test
        }
        joblib.dump(feature_data, save_result('features.pkl'))

        # 保存向量器和编码器
        joblib.dump(self.tfidf_vectorizer, save_result('tfidf_vectorizer.pkl'))
        joblib.dump(self.label_encoder, save_result('label_encoder.pkl'))

        print("特征工程完成！")


def run_feature_engineering():
    """运行特征工程流程"""
    # 在特征工程时不清理results目录，保留数据预处理的结果
    setup_environment(clean_results=False)

    feature_engineer = FeatureEngineer()

    try:
        # 加载处理后的数据
        df = feature_engineer.load_processed_data()
        if df is None:
            return False

        # 标签编码
        df = feature_engineer.encode_labels(df)

        # TF-IDF向量化
        tfidf_features = feature_engineer.tfidf_vectorization(df)

        # 划分数据集
        X_train, X_test, y_train, y_test = feature_engineer.split_dataset(df, tfidf_features)

        # 保存特征
        feature_engineer.save_features(X_train, X_test, y_train, y_test)

        return True

    except Exception as e:
        print(f"特征工程过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_feature_engineering()
    if success:
        print("特征工程完成！")
    else:
        print("特征工程失败，请检查错误信息")