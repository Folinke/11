import os
import shutil
import matplotlib.pyplot as plt
import matplotlib as mpl


def setup_environment(clean_results=True):
    """设置项目环境和目录

    Args:
        clean_results: 是否清理results目录，默认为True
    """
    setup_plot_style()

    # 清理并创建results目录
    results_dir = '../results'
    if clean_results and os.path.exists(results_dir):
        shutil.rmtree(results_dir)

    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    print(f"环境设置完成，结果将保存到: {results_dir}")


def setup_plot_style():
    """设置绘图样式，避免PyCharm显示错误"""
    # 使用Agg后端，避免GUI显示问题
    mpl.use('Agg')
    plt.ioff()

    # 设置中文字体
    try:
        font_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'simhei.ttf')
        if os.path.exists(font_path):
            from matplotlib.font_manager import FontProperties
            font_prop = FontProperties(fname=font_path)
            plt.rcParams['font.family'] = font_prop.get_name()
        else:
            plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi']
    except:
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']

    plt.rcParams['axes.unicode_minus'] = False


def get_data_path():
    """获取数据文件路径"""
    # 数据文件在项目根目录的data文件夹中
    data_path = 'data/网易科技新闻数据_20251113_145615.xlsx'

    if os.path.exists(data_path):
        print(f"找到数据文件: {data_path}")
        return data_path

    # 如果没找到，尝试其他可能的路径
    possible_paths = [
        'data/网易科技新闻数据_20251113_145615.xlsx',
        '../data/网易科技新闻数据_20251113_145615.xlsx',
        '网易科技新闻数据_20251113_145615.xlsx'
    ]

    for path in possible_paths:
        if os.path.exists(path):
            print(f"找到数据文件: {path}")
            return path

    # 列出data目录内容帮助调试
    if os.path.exists('data'):
        print(f"data目录内容: {os.listdir('data')}")

    raise FileNotFoundError(f"未找到数据文件。请确保数据文件在 data/ 目录下")


def save_result(filename, obj=None):
    """保存结果到results目录"""
    result_path = f'../results/{filename}'
    if obj is not None:
        import joblib
        joblib.dump(obj, result_path)
    return result_path


def check_processed_data_exists():
    """检查处理后的数据文件是否存在"""
    processed_data_path = '../results/processed_news_data.csv'
    if not os.path.exists(processed_data_path):
        print(f"错误: 未找到处理后的数据文件 {processed_data_path}")
        print("请先运行 data_preprocessing.py 进行数据预处理")
        return False
    return True


def ensure_results_dir():
    """确保results目录存在"""
    results_dir = '../results'
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    return results_dir