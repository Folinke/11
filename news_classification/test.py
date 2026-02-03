import sys
import pandas as pd
import jieba
import sklearn
from wordcloud import WordCloud
import matplotlib.pyplot as plt

print("=== 环境验证 ===")
print(f"Python: {sys.version}")
print(f"Pandas: {pd.__version__}")
print(f"Scikit-learn: {sklearn.__version__}")

# 测试jieba分词
test_text = "这是一条测试新闻文本"
words = jieba.cut(test_text)
print(f"分词测试: {'/'.join(words)}")

print("✓ 所有组件正常！可以开始新闻文本分类项目。")