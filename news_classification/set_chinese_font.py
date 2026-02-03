import matplotlib.pyplot as plt
import matplotlib

def set_chinese_font():
    """设置matplotlib中文字体"""
    try:
        # 方法1: 使用SimHei字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        print("中文字体设置成功: SimHei")
        return True
    except:
        try:
            # 方法2: 使用系统默认字体
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            print("使用英文字体替代")
            return True
        except Exception as e:
            print(f"字体设置失败: {e}")
            return False

if __name__ == "__main__":
    set_chinese_font()