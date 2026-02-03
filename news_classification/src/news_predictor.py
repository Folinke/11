# src/news_predictor.py
import pandas as pd
import numpy as np
import sys
import os
import joblib

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import save_result, setup_environment
from src.data_preprocessing import DataPreprocessor


class NewsPredictor:
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.model = None
        self.tfidf_vectorizer = None
        self.label_encoder = None
        self.confidence_threshold = 0.3  # 置信度阈值

    def load_models(self):
        """加载训练好的模型和向量器"""
        try:
            model_path = '../results/best_news_classifier.pkl'
            vectorizer_path = '../results/tfidf_vectorizer.pkl'
            encoder_path = '../results/label_encoder.pkl'

            if not os.path.exists(model_path):
                raise FileNotFoundError(f"模型文件不存在: {model_path}。请先运行模型训练")

            self.model = joblib.load(model_path)
            self.tfidf_vectorizer = joblib.load(vectorizer_path)
            self.label_encoder = joblib.load(encoder_path)
            print("加载模型成功！")
            print(f"可用标签: {list(self.label_encoder.classes_)}")

            # 加载性能报告
            performance_path = '../results/model_performance.pkl'
            if os.path.exists(performance_path):
                performance = joblib.load(performance_path)
                print(f"模型类型: {performance.get('best_model', '未知')}")
                print(f"模型性能: {performance.get('accuracy', 0):.4f}")

        except Exception as e:
            print(f"模型加载失败: {e}")
            raise

    def predict_single_news(self, news_content):
        """预测单条新闻"""
        if self.model is None:
            self.load_models()

        # 文本预处理
        cleaned_text = self.preprocessor.clean_text(news_content)
        segmented_text = self.preprocessor.segment_text(cleaned_text)

        # 特征提取
        features = self.tfidf_vectorizer.transform([segmented_text])

        # 预测
        prediction = self.model.predict(features)[0]
        probability = self.model.predict_proba(features)[0]

        # 获取预测结果
        predicted_label = self.label_encoder.inverse_transform([prediction])[0]

        # 获取所有类别的概率
        probabilities = {}
        for i, label in enumerate(self.label_encoder.classes_):
            probabilities[label] = probability[i]

        # 按概率排序
        sorted_probabilities = dict(
            sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        )

        # 检查置信度
        top_prob = max(probabilities.values())
        if top_prob < self.confidence_threshold:
            predicted_label = "低置信度预测"

        return predicted_label, sorted_probabilities, top_prob

    def predict_batch(self, news_list):
        """批量预测"""
        predictions = []

        for i, news in enumerate(news_list):
            try:
                predicted_label, probabilities, confidence = self.predict_single_news(news)

                # 获取前3个最可能的类别
                top_categories = list(probabilities.items())[:3]

                predictions.append({
                    '序号': i + 1,
                    '新闻内容': news[:80] + '...' if len(news) > 80 else news,
                    '预测分类': predicted_label,
                    '置信度': f"{confidence:.4f}",
                    'Top3类别': " | ".join([f"{cat}({prob:.3f})" for cat, prob in top_categories])
                })
            except Exception as e:
                print(f"预测第{i + 1}条新闻时出错: {e}")
                predictions.append({
                    '序号': i + 1,
                    '新闻内容': news[:80] + '...' if len(news) > 80 else news,
                    '预测分类': '预测失败',
                    '置信度': '0.0000',
                    'Top3类别': '无'
                })

        return pd.DataFrame(predictions)


def run_prediction_demo():
    """运行预测演示"""
    setup_environment(clean_results=False)

    predictor = NewsPredictor()

    try:
        predictor.load_models()

        # 改进的测试新闻 - 更符合实际类别特征
        test_news = [
            # 人工智能 -> 科技科普
            "深度学习神经网络在图像识别领域取得突破性进展，准确率达到99%",
            # 航天 -> 科技科普
            "中国空间站完成在轨建造，开展多项科学实验研究",
            # 5G通信 -> 通信
            "5G网络覆盖全国主要城市，下载速度提升10倍",
            # 基因编辑 -> 科技科普
            "CRISPR基因编辑技术成功治疗遗传性疾病",
            # 新能源汽车 -> 数码
            "电动汽车续航突破1000公里，快充技术大幅进步",
            # 智能手机 -> 手机
            "新款智能手机搭载AI芯片，拍照效果显著提升",
            # 互联网 -> 互联网
            "云计算服务平台用户数量突破10亿，数字化转型加速",
            # 芯片技术 -> 数码
            "国产7纳米芯片量产，打破国外技术垄断"
        ]

        print("=== 新闻分类预测测试 ===")
        results = predictor.predict_batch(test_news)

        # 显示结果
        pd.set_option('display.max_colwidth', 120)
        print("\n预测结果:")
        print(results[['序号', '新闻内容', '预测分类', '置信度', 'Top3类别']].to_string(index=False))

        # 保存预测结果
        results.to_csv('../results/预测结果示例.csv', index=False, encoding='utf-8-sig')
        print("\n预测结果已保存到: ../results/预测结果示例.csv")

        # 性能分析
        print(f"\n置信度阈值: {predictor.confidence_threshold}")
        high_confidence = results[results['置信度'].astype(float) >= predictor.confidence_threshold]
        print(f"高置信度预测数量: {len(high_confidence)}/{len(results)}")

        return True

    except Exception as e:
        print(f"预测过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_prediction_demo()
    if success:
        print("\n预测演示完成！")
    else:
        print("预测演示失败，请检查错误信息")