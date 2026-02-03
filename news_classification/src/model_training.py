import pandas as pd
import numpy as np
import sys
import os
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import save_result, setup_environment, setup_plot_style


class NewsClassifier:
    def __init__(self):
        # 使用类别权重来处理不平衡数据
        self.models = {
            'SVM': SVC(probability=True, random_state=42, class_weight='balanced'),
            'RandomForest': RandomForestClassifier(random_state=42, class_weight='balanced', n_estimators=100),
            'NaiveBayes': MultinomialNB(alpha=0.1),
            'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
        }

        self.best_model = None
        self.best_model_name = None
        self.best_score = 0
        self.all_results = {}

    def load_features(self):
        """加载特征数据"""
        feature_path = '../results/features.pkl'
        if not os.path.exists(feature_path):
            print(f"错误: 特征文件不存在: {feature_path}。请先运行特征工程")
            return None

        feature_data = joblib.load(feature_path)
        return feature_data

    def load_label_encoder(self):
        """加载标签编码器"""
        encoder_path = '../results/label_encoder.pkl'
        if not os.path.exists(encoder_path):
            print(f"错误: 标签编码器文件不存在: {encoder_path}。请先运行特征工程")
            return None

        return joblib.load(encoder_path)

    def compute_class_weights(self, y):
        """计算类别权重"""
        classes = np.unique(y)
        weights = compute_class_weight('balanced', classes=classes, y=y)
        return dict(zip(classes, weights))

    def train_models(self, X_train, y_train, X_test, y_test):
        """训练多个模型并比较 - 改进版"""
        results = {}

        # 计算类别权重
        class_weights = self.compute_class_weights(y_train)
        print(f"类别权重: {class_weights}")

        for name, model in self.models.items():
            print(f"\n训练 {name}...")

            try:
                if name == 'SVM':
                    # SVM参数调优 - 简化参数空间
                    param_grid = {
                        'C': [0.1, 1, 10],
                        'kernel': ['linear', 'rbf'],
                        'gamma': ['scale']
                    }
                    grid_search = GridSearchCV(
                        model, param_grid, cv=3, n_jobs=-1, scoring='f1_weighted'
                    )
                    grid_search.fit(X_train, y_train)
                    best_model = grid_search.best_estimator_
                    results[name] = {
                        'model': best_model,
                        'params': grid_search.best_params_,
                        'train_score': grid_search.best_score_
                    }
                elif name == 'RandomForest':
                    # 随机森林使用默认参数，但增加树的数量
                    model.fit(X_train, y_train)
                    train_score = model.score(X_train, y_train)
                    results[name] = {
                        'model': model,
                        'train_score': train_score
                    }
                elif name == 'NaiveBayes':
                    # 朴素贝叶斯
                    model.fit(X_train, y_train)
                    train_score = model.score(X_train, y_train)
                    results[name] = {
                        'model': model,
                        'train_score': train_score
                    }
                else:  # LogisticRegression
                    # 逻辑回归
                    model.fit(X_train, y_train)
                    train_score = model.score(X_train, y_train)
                    results[name] = {
                        'model': model,
                        'train_score': train_score
                    }

                # 测试集评估
                y_pred = results[name]['model'].predict(X_test)
                test_accuracy = accuracy_score(y_test, y_pred)
                test_f1 = f1_score(y_test, y_pred, average='weighted')

                results[name]['test_accuracy'] = test_accuracy
                results[name]['test_f1'] = test_f1

                print(f"{name} - 训练集准确率: {results[name].get('train_score', 0):.4f}")
                print(f"{name} - 测试集准确率: {test_accuracy:.4f}")
                print(f"{name} - 测试集F1分数: {test_f1:.4f}")

                # 更新最佳模型 - 使用F1分数作为主要指标
                if test_f1 > self.best_score:
                    self.best_score = test_f1
                    self.best_model = results[name]['model']
                    self.best_model_name = name

            except Exception as e:
                print(f"训练{name}时出错: {e}")
                continue

        self.all_results = results
        return results

    def evaluate_model(self, model, X_test, y_test, label_names):
        """模型评估"""
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)

        # 分类报告 - 设置zero_division参数避免警告
        print("\n详细分类报告:")
        print(classification_report(y_test, y_pred, target_names=label_names, zero_division=0))

        # 混淆矩阵
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=label_names, yticklabels=label_names)
        plt.title('混淆矩阵')
        plt.xlabel('预测标签')
        plt.ylabel('真实标签')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(save_result('混淆矩阵.png'), dpi=300, bbox_inches='tight')
        plt.close()

        # 模型性能总结
        accuracy = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
        weighted_f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

        print(f"\n模型性能总结:")
        print(f"测试集准确率: {accuracy:.4f}")
        print(f"宏平均F1分数: {macro_f1:.4f}")
        print(f"加权平均F1分数: {weighted_f1:.4f}")

        # 打印每个类别的样本数量
        print(f"\n各类别样本数量:")
        unique, counts = np.unique(y_test, return_counts=True)
        for label, count in zip(label_names[unique], counts):
            print(f"  {label}: {count}个样本")

        return y_pred, y_prob

    def compare_models(self):
        """比较所有模型性能"""
        if not self.all_results:
            print("没有可比较的模型结果")
            return

        print("\n" + "=" * 60)
        print("模型性能比较")
        print("=" * 60)

        comparison_data = []
        for name, result in self.all_results.items():
            comparison_data.append({
                '模型': name,
                '训练准确率': f"{result.get('train_score', 0):.4f}",
                '测试准确率': f"{result.get('test_accuracy', 0):.4f}",
                '测试F1分数': f"{result.get('test_f1', 0):.4f}"
            })

        comparison_df = pd.DataFrame(comparison_data)
        print(comparison_df.to_string(index=False))

        # 保存比较结果
        comparison_df.to_csv('../results/模型性能比较.csv', index=False, encoding='utf-8-sig')

    def save_model(self):
        """保存模型"""
        if self.best_model is not None:
            joblib.dump(self.best_model, save_result('best_news_classifier.pkl'))
            print(f"\n最佳模型已保存: {self.best_model_name}")
            print(f"测试集F1分数: {self.best_score:.4f}")

            # 保存模型性能报告
            performance_report = {
                'best_model': self.best_model_name,
                'accuracy': self.best_score,
                'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                'all_results': self.all_results
            }
            joblib.dump(performance_report, save_result('model_performance.pkl'))
        else:
            print("没有可保存的模型")


def run_model_training():
    """运行模型训练流程"""
    # 在模型训练时不清理results目录，保留之前的结果
    setup_environment(clean_results=False)
    setup_plot_style()

    classifier = NewsClassifier()

    try:
        # 加载特征
        feature_data = classifier.load_features()
        if feature_data is None:
            return False

        X_train = feature_data['X_train']
        X_test = feature_data['X_test']
        y_train = feature_data['y_train']
        y_test = feature_data['y_test']

        # 加载标签编码器
        label_encoder = classifier.load_label_encoder()
        if label_encoder is None:
            return False

        label_names = label_encoder.classes_

        print("开始训练模型...")
        print(f"训练集样本数: {X_train.shape[0]}")
        print(f"测试集样本数: {X_test.shape[0]}")
        print(f"特征维度: {X_train.shape[1]}")
        print(f"类别数量: {len(label_names)}")

        # 训练模型
        results = classifier.train_models(X_train, y_train, X_test, y_test)

        # 比较所有模型
        classifier.compare_models()

        # 评估最佳模型
        print(f"\n" + "=" * 50)
        print(f"最佳模型评估: {classifier.best_model_name}")
        print("=" * 50)
        y_pred, y_prob = classifier.evaluate_model(
            classifier.best_model, X_test, y_test, label_names
        )

        # 保存最佳模型
        classifier.save_model()

        return True

    except Exception as e:
        print(f"模型训练过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_model_training()
    if success:
        print("\n" + "=" * 50)
        print("模型训练完成！")
        print("=" * 50)
    else:
        print("\n" + "=" * 50)
        print("模型训练失败，请检查错误信息")
        print("=" * 50)