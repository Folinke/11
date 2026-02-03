import pandas as pd
import numpy as np
import jieba
import re
import sys
import os
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入utils
from src.utils import save_result, setup_environment, get_data_path, setup_plot_style


class DataPreprocessor:
    def __init__(self):
        self.stop_words = self.load_stopwords()
        setup_plot_style()  # 设置绘图样式

    def load_stopwords(self):
        """加载停用词表 - 改进版"""
        stop_words = set([
            # 基础停用词
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一',
            '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着',
            '没有', '看', '好', '自己', '这', '那', '他', '她', '它', '我们', '你们',
            '他们', '这个', '那个', '这些', '那些', '这样', '那样', '什么', '怎么',
            '为什么', '可以', '因为', '所以', '但是', '然后', '现在', '今天', '昨天',

            # 新增停用词 - 基于高频词分析
            '网站', '摘要', '发布', '体验','日外','对话','外媒','为何','终于','可能',
            '新闻', '消息', '报道', '资讯', '快讯', '动态', '最新', '今日', '日前',
            '据悉', '了解到', '了解到', '获悉', '表示', '称', '指出', '认为', '据悉',
            '据了解', '据介绍', '据了解', '据了解', '据介绍', '据介绍', '据介绍',
            '科技', '技术', '发展', '创新', '研发', '应用', '产品', '服务', '平台',
            '系统', '设备', '终端', '数字', '网络', '互联网', '数据', '信息',
            '公司', '企业', '机构', '组织', '部门', '中心', '研究院', '实验室',
            '市场', '行业', '产业', '领域', '方面', '问题', '挑战', '机遇', '趋势',
            '用户', '客户', '消费者', '人群', '群体', '社会', '国家', '全球', '世界',
            '时间', '时期', '阶段', '过程', '方式', '方法', '手段', '途径', '渠道',
            '工作', '项目', '工程', '计划', '方案', '措施', '政策', '法规', '标准',
            '研究', '分析', '调查', '测试', '实验', '验证', '评估', '监测', '检测',
            '建设', '建立', '创建', '设立', '成立', '启动', '开展', '实施', '推进',
            '提升', '提高', '增强', '加强', '改善', '改进', '优化', '完善', '升级',
            '增长', '增加', '扩大', '扩展', '延伸', '深化', '深入', '突破', '创新',
            '成功', '完成', '实现', '达到', '取得', '获得', '赢得', '创造', '打造'
        ])

        # 添加更多通用停用词
        general_stopwords = [
            '之', '与', '于', '而', '且', '或', '乃', '及', '以及', '并且', '或者',
            '虽然', '但是', '然而', '尽管', '即使', '如果', '只要', '只有', '除非',
            '因为', '所以', '因此', '于是', '从而', '进而', '从而', '不仅', '而且',
            '既', '又', '一边', '一面', '一方面', '另一方面', '首先', '其次', '最后',
            '总之', '总而言之', '例如', '比如', '譬如', '正如', '就像', '好像',
            '关于', '对于', '针对', '根据', '依据', '按照', '通过', '经过', '由于',
            '为了', '因为', '所以', '因此', '于是', '从而', '进而', '然后', '接着',
            '随后', '之后', '以前', '之前', '以后', '之后', '同时', '同样', '类似',
            '特别', '尤其', '格外', '十分', '非常', '极其', '相当', '比较', '相对',
            '一定', '肯定', '确实', '实在', '真正', '完全', '彻底', '全部', '所有',
            '每个', '各个', '各种', '各类', '种种', '诸多', '若干', '一些', '一点',
            '部分', '局部', '整体', '总体', '全局', '全面', '全方位', '多角度'
        ]

        stop_words.update(general_stopwords)
        return stop_words

    def clean_text(self, text):
        """改进的文本清洗"""
        if pd.isna(text):
            return ""

        text = str(text)

        # 去除HTML标签
        text = re.sub(r'<[^>]+>', '', text)
        # 去除URL链接
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        # 去除邮箱
        text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '', text)
        # 去除数字和英文
        text = re.sub(r'[a-zA-Z0-9]', '', text)
        # 去除特殊字符，只保留中文和基本标点
        text = re.sub(r'[^\u4e00-\u9fa5，。！？；：""''（）《》【】]', ' ', text)
        # 去除多余空格
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def segment_text(self, text):
        """改进的中文分词"""
        # 添加自定义词典，提高分词准确性
        jieba.add_word('人工智能')
        jieba.add_word('机器学习')
        jieba.add_word('深度学习')
        jieba.add_word('神经网络')
        jieba.add_word('大数据')
        jieba.add_word('云计算')
        jieba.add_word('物联网')
        jieba.add_word('5G技术')
        jieba.add_word('区块链')
        jieba.add_word('元宇宙')
        jieba.add_word('虚拟现实')
        jieba.add_word('增强现实')
        jieba.add_word('自动驾驶')
        jieba.add_word('新能源汽车')
        jieba.add_word('智能手机')
        jieba.add_word('芯片技术')

        words = jieba.cut(text)
        # 去除停用词和单字，保留有意义的词汇
        words = [word for word in words if word not in self.stop_words and len(word) > 1]
        return ' '.join(words)

    def load_data(self, file_path):
        """加载数据"""
        try:
            df = pd.read_excel(file_path)
            print(f"数据形状: {df.shape}")
            print(f"数据列名: {df.columns.tolist()}")

            # 根据图片中的数据结构，检查可能的列名
            if 'category' in df.columns:
                print(f"分类分布:\n{df['category'].value_counts()}")
            elif '栏目' in df.columns:
                print(f"栏目分布:\n{df['栏目'].value_counts()}")
            else:
                # 如果没有找到分类列，使用第一列作为分类
                print(f"第一列分布:\n{df.iloc[:, 0].value_counts()}")

            return df
        except Exception as e:
            print(f"读取数据文件失败: {e}")
            raise

    def preprocess_data(self, df):
        """数据预处理"""
        # 数据清洗
        df = df.drop_duplicates()

        # 根据图片中的数据结构确定列名
        if 'category' in df.columns:
            category_col = 'category'
            # 假设新闻内容在'title'列
            content_col = 'title'
        elif '栏目' in df.columns:
            category_col = '栏目'
            content_col = '新闻内容'
        else:
            # 如果没有找到分类列，使用第一列作为分类，第二列作为内容
            category_col = df.columns[0]
            content_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]

        print(f"使用分类列: {category_col}")
        print(f"使用内容列: {content_col}")

        # 删除缺失值
        df = df.dropna(subset=[content_col, category_col])

        print("正在进行文本清洗和分词...")
        df['清洗内容'] = df[content_col].apply(self.clean_text)
        df['分词内容'] = df['清洗内容'].apply(self.segment_text)

        # 过滤空文本
        df = df[df['分词内容'].str.len() > 0]

        # 保存分类列名
        df['category'] = df[category_col]

        print(f"预处理后数据形状: {df.shape}")
        return df

    def analyze_word_frequency(self, df):
        """分析词频并生成改进的可视化"""
        # 统计所有词汇
        all_words = []
        for text in df['分词内容']:
            if pd.isna(text):
                continue
            words = str(text).split()
            all_words.extend(words)

        word_freq = Counter(all_words)

        # 过滤掉仍然存在的停用词
        filtered_word_freq = Counter()
        for word, count in word_freq.items():
            if word not in self.stop_words and len(word) > 1:
                filtered_word_freq[word] = count

        # 获取前20个高频词用于分析
        top_words = filtered_word_freq.most_common(20)

        print("Top 20 高频词分析:")
        for i, (word, count) in enumerate(top_words, 1):
            print(f"{i:2d}. {word}: {count}次")

        return filtered_word_freq

    def visualize_data(self, df):
        """改进的数据可视化"""
        # 1. 各分类新闻数量分布
        plt.figure(figsize=(12, 6))
        category_counts = df['category'].value_counts()
        bars = plt.bar(range(len(category_counts)), category_counts.values, color='skyblue')
        plt.title('各分类新闻数量分布', fontsize=14, fontweight='bold')
        plt.xlabel('分类')
        plt.ylabel('数量')
        plt.xticks(range(len(category_counts)), category_counts.index, rotation=45)

        # 在柱状图上添加数值
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{int(height)}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(save_result('分类分布.png'), dpi=300, bbox_inches='tight')
        plt.close()

        # 2. 词频分析
        word_freq = self.analyze_word_frequency(df)
        top_words = word_freq.most_common(15)  # 取前15个

        # 创建高质量的高频词分布图
        self.create_improved_word_frequency_chart(top_words)

        # 3. 词云图
        all_text = ' '.join(df['分词内容'].tolist())

        # 设置字体路径
        font_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'simhei.ttf')
        if not os.path.exists(font_path):
            font_path = None

        wordcloud = WordCloud(
            font_path=font_path,
            width=800,
            height=400,
            background_color='white',
            max_words=100,
            colormap='viridis'
        ).generate(all_text)

        plt.figure(figsize=(12, 6))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title('新闻词云图（改进版）', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_result('词云图.png'), dpi=300, bbox_inches='tight')
        plt.close()

        # 4. 各类别关键词分析
        self.analyze_category_keywords(df)

        return df

    def create_improved_word_frequency_chart(self, top_words):
        """创建改进的高频词分布图"""
        words, counts = zip(*top_words)

        plt.figure(figsize=(14, 8))

        # 创建水平条形图，更易阅读
        y_pos = np.arange(len(words))
        colors = plt.cm.viridis(np.linspace(0, 1, len(words)))

        bars = plt.barh(y_pos, counts, color=colors, alpha=0.7)
        plt.yticks(y_pos, words)
        plt.xlabel('出现频次')
        plt.title('Top 15 高频词分布（改进版）', fontsize=16, fontweight='bold')

        # 在条形右侧添加数值
        for i, (bar, count) in enumerate(zip(bars, counts)):
            width = bar.get_width()
            plt.text(width + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2.,
                     f'{count}', ha='left', va='center', fontsize=10)

        plt.gca().invert_yaxis()  # 反转y轴，使最高频词在顶部
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_result('高频词分布_改进版.png'), dpi=300, bbox_inches='tight')
        plt.close()

        # 同时创建饼图版本
        plt.figure(figsize=(12, 8))
        wedges, texts, autotexts = plt.pie(counts, labels=words, autopct='%1.1f%%',
                                           startangle=90, colors=colors)

        # 美化饼图文本 - 修复拼写错误
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')  # 修复：autotekt -> autotext
            autotext.set_fontsize(9)

        plt.title('Top 15 高频词分布饼图', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_result('高频词分布饼图_改进版.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def analyze_category_keywords(self, df):
        """分析每个类别的关键词"""
        print("\n各类别关键词分析:")

        categories = df['category'].unique()
        category_keywords = {}

        for category in categories:
            category_texts = df[df['category'] == category]['分词内容']
            all_words = []
            for text in category_texts:
                if pd.isna(text):
                    continue
                words = str(text).split()
                all_words.extend(words)

            word_freq = Counter(all_words)
            # 过滤停用词并取前10个
            top_keywords = [(word, count) for word, count in word_freq.most_common(20)
                            if word not in self.stop_words and len(word) > 1][:10]

            category_keywords[category] = top_keywords

            print(f"\n{category}:")
            for word, count in top_keywords:
                print(f"  {word}: {count}次")

        # 可视化各类别关键词
        self.visualize_category_keywords(category_keywords)

    def visualize_category_keywords(self, category_keywords):
        """可视化各类别关键词"""
        fig, axes = plt.subplots(3, 3, figsize=(18, 12))
        axes = axes.flatten()

        for idx, (category, keywords) in enumerate(category_keywords.items()):
            if idx >= len(axes):
                break

            words, counts = zip(*keywords) if keywords else ([], [])

            ax = axes[idx]
            if words:
                y_pos = np.arange(len(words))
                ax.barh(y_pos, counts, color=plt.cm.Set3(np.linspace(0, 1, len(words))))
                ax.set_yticks(y_pos)
                ax.set_yticklabels(words)
                ax.set_xlabel('频次')
                ax.set_title(f'{category}关键词', fontweight='bold')
                ax.invert_yaxis()

        # 隐藏多余的子图
        for idx in range(len(category_keywords), len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()
        plt.savefig(save_result('各类别关键词分析.png'), dpi=300, bbox_inches='tight')
        plt.close()


def run_data_preprocessing():
    """运行数据预处理流程"""
    # 只在数据预处理时清理results目录
    setup_environment(clean_results=True)

    preprocessor = DataPreprocessor()

    try:
        data_path = get_data_path()
        df = preprocessor.load_data(data_path)
        df_processed = preprocessor.preprocess_data(df)
        df_processed = preprocessor.visualize_data(df_processed)

        # 保存处理后的数据
        df_processed.to_csv(save_result('processed_news_data.csv'), index=False, encoding='utf-8-sig')
        print("处理后的数据已保存到 processed_news_data.csv")

        return True

    except Exception as e:
        print(f"数据预处理过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_data_preprocessing()
    if success:
        print("数据预处理完成！")
    else:
        print("数据预处理失败，请检查错误信息")