import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import re
from urllib.parse import urljoin, urlparse
import json
import os
from datetime import datetime, timedelta
import hashlib
import glob


class NetEaseTechSpider:
    def __init__(self):
        self.session = requests.Session()
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        }
        self.data = []
        self.visited_urls = set()
        self.url_hashes = set()

    def cleanup_old_files(self):
        """清理旧的临时数据文件"""
        print("清理旧的临时数据文件...")
        # 只清理temp_data目录，不清理当前目录的Excel文件
        if os.path.exists('temp_data'):
            temp_files = glob.glob('temp_data/*.xlsx')
            for file in temp_files:
                try:
                    os.remove(file)
                    print(f"已删除临时文件: {file}")
                except Exception as e:
                    print(f"删除临时文件失败 {file}: {e}")

    def get_url_hash(self, url):
        """生成URL的哈希值用于去重"""
        return hashlib.md5(url.encode('utf-8')).hexdigest()

    def get_content_hash(self, content):
        """生成内容哈希值用于去重"""
        if not content:
            return None
        content_sample = content[:500] if len(content) > 500 else content
        return hashlib.md5(content_sample.encode('utf-8')).hexdigest()

    def get_page_content(self, url, max_retries=3):
        """获取页面内容"""
        for attempt in range(max_retries):
            try:
                response = self.session.get(url, headers=self.headers, timeout=15)
                response.encoding = 'utf-8'
                if response.status_code == 200:
                    return BeautifulSoup(response.text, 'html.parser')
                elif response.status_code == 404:
                    print(f"页面不存在: {url}")
                    return None
                else:
                    print(f"请求失败，状态码: {response.status_code}")
            except Exception as e:
                print(f"请求异常: {e}, 尝试重新连接... ({attempt + 1}/{max_retries})")
                time.sleep(3)
        return None

    def crawl_tech_homepage(self):
        """爬取科技首页获取更多新闻"""
        print("爬取科技首页获取更多新闻...")
        homepage_url = "https://tech.163.com/"
        soup = self.get_page_content(homepage_url)
        if not soup:
            return []

        all_news = []

        # 从首页提取新闻链接
        selectors = [
            'h3 a',
            'h4 a',
            'h2 a',
            'div.news_item a',
            'a[href*="article"]'
        ]

        for selector in selectors:
            links = soup.select(selector)
            for link in links:
                try:
                    title = link.get_text().strip()
                    href = link.get('href')

                    if (href and title and len(title) > 10 and
                            not any(word in title.lower() for word in ['首页', '导航', '更多', '专题'])):

                        full_url = urljoin(homepage_url, href)
                        url_hash = self.get_url_hash(full_url)

                        if (self.is_valid_news_url(full_url) and
                                url_hash not in self.visited_urls and
                                full_url not in self.visited_urls):

                            # 根据URL判断栏目
                            category = self.detect_category_from_url(full_url)

                            news_item = {
                                'title': title,
                                'url': full_url,
                                'category': category,
                                'url_hash': url_hash,
                                'source': 'homepage'
                            }

                            detail_news = self.parse_news_detail(news_item)
                            if detail_news:
                                all_news.append(detail_news)
                                self.visited_urls.add(full_url)
                                self.visited_urls.add(url_hash)

                except Exception:
                    continue

        return all_news

    def detect_category_from_url(self, url):
        """根据URL判断新闻所属栏目"""
        category_mapping = {
            'smart': '智能',
            'internet': '互联网',
            '5g': '5G',
            'telecom': '通信',
            'techscience': '科技科普',
            'S1554800475317': '数码',
            'hea': '家居',
            'metaverse_2022': '元宇宙',
            'mobile': '手机',
            'dy': '综合',  # 网易号
            'tech': '科技'
        }

        for pattern, category in category_mapping.items():
            if pattern in url:
                return category
        return '综合'

    def parse_news_list_comprehensive(self, url, category_name, max_pages=10):
        """综合解析新闻列表页，支持翻页"""
        print(f"正在解析栏目: {category_name}")
        all_news = []

        # 生成所有要爬取的页面URL
        page_urls = self.generate_page_urls(url, category_name, max_pages)

        for page_num, page_url in enumerate(page_urls, 1):
            print(f"解析第 {page_num} 页: {page_url}")
            soup = self.get_page_content(page_url)
            if not soup:
                print("获取页面内容失败或页面不存在")
                if page_num > 1:  # 如果第一页之后出现404，说明没有更多页面了
                    break
                continue

            news_list = []

            # 多种选择器组合
            selectors = [
                'h3 a', 'h4 a', 'h2 a', 'h1 a',
                'div.news_item a', 'li.news_item a',
                'div.post_title a', 'div.title a',
                'a.news_title', 'a.news-item',
                'div.content h3 a', 'div.article h3 a',
                'ul.list li a', 'ol.list li a',
                'a[href*="article"]', 'a[href*="news"]'
            ]

            for selector in selectors:
                try:
                    links = soup.select(selector)
                    for link in links:
                        try:
                            title = link.get_text().strip()
                            href = link.get('href')

                            if (href and title and len(title) > 8 and
                                    not any(word in title.lower() for word in
                                            ['首页', '导航', '更多', '专题', '图片', '下载', '视频', '活动'])):

                                full_url = urljoin(page_url, href)
                                url_hash = self.get_url_hash(full_url)

                                if (self.is_valid_news_url(full_url) and
                                        url_hash not in self.visited_urls and
                                        full_url not in self.visited_urls):
                                    news_list.append({
                                        'title': title,
                                        'url': full_url,
                                        'category': category_name,
                                        'url_hash': url_hash
                                    })
                                    self.visited_urls.add(full_url)
                                    self.visited_urls.add(url_hash)

                        except Exception as e:
                            continue
                except Exception as e:
                    continue

            # 去重
            unique_news = []
            seen_hashes = set()
            for news in news_list:
                if news['url_hash'] not in seen_hashes:
                    unique_news.append(news)
                    seen_hashes.add(news['url_hash'])

            print(f"第 {page_num} 页找到 {len(unique_news)} 个新闻链接")
            all_news.extend(unique_news)

            # 如果当前页面没有找到新闻链接，可能是最后一页
            if len(unique_news) == 0 and page_num > 1:
                print(f"第 {page_num} 页没有找到新闻链接，停止翻页")
                break

            # 页面间延迟
            time.sleep(1)

        print(f"总共找到 {len(all_news)} 个新闻链接")
        return all_news

    def generate_page_urls(self, base_url, category_name, max_pages):
        """根据栏目类型生成翻页URL"""
        page_urls = [base_url]

        # 根据不同栏目类型生成翻页URL
        if category_name == '科技科普':
            # 科技科普栏目翻页规则
            for page in range(2, max_pages + 1):
                page_url = f"https://tech.163.com/special/techscience_{str(page).zfill(2)}/"
                page_urls.append(page_url)

        elif category_name == '互联网':
            # 互联网栏目翻页规则 - 20页
            for page in range(2, max_pages + 1):
                page_url = f"https://tech.163.com/special/it_2016_{str(page).zfill(2)}/"
                page_urls.append(page_url)

        elif category_name == '5G':
            # 5G栏目翻页规则
            for page in range(2, max_pages + 1):
                page_url = f"https://tech.163.com/special/5G_2019_{str(page).zfill(2)}/"
                page_urls.append(page_url)

        elif category_name == '通信':
            # 通信栏目翻页规则
            for page in range(2, max_pages + 1):
                page_url = f"https://tech.163.com/special/telecom_{str(page).zfill(2)}/"
                page_urls.append(page_url)

        elif category_name == '智能':
            # 智能栏目翻页规则 - 20页
            for page in range(2, max_pages + 1):
                page_url = f"https://tech.163.com/special/smart_{str(page).zfill(2)}/"
                page_urls.append(page_url)

        elif category_name == '数码':
            # 数码栏目翻页规则
            for page in range(2, max_pages + 1):
                page_url = f"https://tech.163.com/special/S1554800475317_{str(page).zfill(2)}/"
                page_urls.append(page_url)

        elif category_name == '元宇宙':
            # 元宇宙栏目翻页规则
            for page in range(2, max_pages + 1):
                page_url = f"https://tech.163.com/special/metaverse_2022_{str(page).zfill(2)}/"
                page_urls.append(page_url)

        elif category_name == '手机':
            # 手机栏目翻页规则 - 尝试多种可能的翻页格式
            for page in range(2, max_pages + 1):
                # 尝试第一种格式
                page_url = f"https://mobile.163.com/special/index_{page}.html"
                page_urls.append(page_url)
                # 尝试第二种格式
                page_url = f"https://mobile.163.com/special/002587SG/index_{str(page).zfill(2)}.html"
                page_urls.append(page_url)

        elif category_name == '家居':
            # 家居栏目翻页规则
            for page in range(2, max_pages + 1):
                page_url = f"https://hea.163.com/{page}.html"
                page_urls.append(page_url)

        return page_urls

    def is_valid_news_url(self, url):
        """判断是否为有效的新闻URL"""
        valid_patterns = [
            r'.*\.163\.com/.*/\d{2}/.*\.html',
            r'.*\.163\.com/\d{4}/\d{4}/.*\.html',
            r'.*\/article\/.*',
            r'.*\/dy\/article\/.*',
            r'.*\/tech\/article\/.*',
            r'.*\/mobile\/article\/.*',
            r'.*\/digi\/article\/.*',
            r'.*\/hea\/.*',
            r'.*\/special\/.*'
        ]

        invalid_patterns = [
            r'.*\.jpg.*', r'.*\.png.*', r'.*\.css.*', r'.*\.js.*',
            r'.*#.*', r'.*javascript:.*', r'.*\.zip.*', r'.*\.pdf.*',
            r'.*video.*', r'.*photo.*', r'.*slide.*', r'.*game.*'
        ]

        url_lower = url.lower()

        # 检查无效模式
        for pattern in invalid_patterns:
            if re.match(pattern, url_lower):
                return False

        # 检查有效模式
        for pattern in valid_patterns:
            if re.match(pattern, url_lower):
                return True

        return False

    def parse_news_detail(self, news_item):
        """解析新闻详情页"""
        try:
            print(f"解析详情页: {news_item['title'][:30]}...")
            soup = self.get_page_content(news_item['url'])
            if not soup:
                return None

            # 提取发布时间
            time_patterns = [
                'div.post_time_source',
                'span.time',
                'div.pub_time',
                'div.artInfo span',
                'div.post-time',
                'meta[property="article:published_time"]',
                'meta[name="publishdate"]',
                'meta[name="og:time"]',
                'div.artInfo'
            ]

            publish_time = ''
            for pattern in time_patterns:
                try:
                    if pattern.startswith('meta'):
                        time_elem = soup.select_one(pattern)
                        if time_elem and time_elem.get('content'):
                            time_text = time_elem['content']
                            time_match = re.search(r'\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}', time_text)
                            if time_match:
                                publish_time = time_match.group().replace('T', ' ')
                                break
                    else:
                        time_elem = soup.select_one(pattern)
                        if time_elem:
                            time_text = time_elem.get_text().strip()
                            time_formats = [
                                r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}',
                                r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}',
                                r'\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}',
                                r'\d{4}年\d{2}月\d{2}日 \d{2}:\d{2}'
                            ]
                            for time_format in time_formats:
                                time_match = re.search(time_format, time_text)
                                if time_match:
                                    publish_time = time_match.group()
                                    break
                            if publish_time:
                                break
                except:
                    continue

            # 提取新闻内容
            content_selectors = [
                'div.post_text',
                'div.artContent',
                'div.content',
                'div.article',
                'div.article-content',
                'div.main-content',
                'div.post_body',
                'div#endText',
                'div.artical-importantPic'
            ]

            content = ''
            for selector in content_selectors:
                try:
                    content_elem = soup.select_one(selector)
                    if content_elem:
                        for script in content_elem(
                                ["script", "style", "div.recommend", "div.comment", "div.related", "div.ad"]):
                            script.decompose()
                        content = content_elem.get_text().strip()
                        content = re.sub(r'\s+', ' ', content)
                        if len(content) > 100:
                            break
                except:
                    continue

            if content and len(content) > 100:
                content_hash = self.get_content_hash(content)

                if content_hash in self.url_hashes:
                    print("内容重复，跳过")
                    return None

                news_item['publish_time'] = publish_time
                news_item['content'] = content
                news_item['crawl_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                news_item['content_length'] = len(content)
                news_item['content_hash'] = content_hash

                self.url_hashes.add(content_hash)
                print(f"成功解析详情页，内容长度: {len(content)}")
                return news_item
            else:
                print(f"内容过短或未找到新闻内容，长度: {len(content) if content else 0}")

        except Exception as e:
            print(f"解析详情页出错: {e}")

        return None

    def crawl_category_with_multiple_strategies(self, category_url, category_name, target_count=200):
        """使用多种策略爬取栏目新闻"""
        print(f"\n{'=' * 50}")
        print(f"开始爬取栏目: {category_name}")
        print(f"{'=' * 50}")

        all_news = []

        # 策略1: 直接爬取栏目页面（支持翻页）
        print("策略1: 直接爬取栏目页面（支持翻页）")

        # 根据不同栏目设置不同的最大页数
        if category_name in ['互联网', '智能']:
            max_pages = 20  # 互联网和智能栏目翻20页
        elif category_name == '数码':
            max_pages = 5  # 数码栏目数据量较大，减少页数
        else:
            max_pages = 10  # 其他栏目翻10页

        news_list = self.parse_news_list_comprehensive(category_url, category_name, max_pages)

        success_count = 0
        for i, news_item in enumerate(news_list):
            if len(all_news) >= target_count:
                print(f"已达到目标数量 {target_count}，停止当前栏目爬取")
                break

            print(f"进度: {i + 1}/{len(news_list)}")
            detail_news = self.parse_news_detail(news_item)
            if detail_news:
                all_news.append(detail_news)
                success_count += 1
                print(f"✓ 成功: {detail_news['title'][:40]}...")
            else:
                print(f"✗ 失败: {news_item['title'][:40]}...")

            time.sleep(1)  # 请求间隔

        print(f"策略1完成: {success_count}/{len(news_list)} 条新闻")
        print(f"累计: {len(all_news)}/{target_count}")

        # 策略2: 从科技首页补充相关新闻（如果数据量不足）
        if len(all_news) < target_count * 0.7:
            print("\n策略2: 从科技首页补充数据")
            homepage_news = self.crawl_tech_homepage()

            # 过滤出当前栏目的新闻
            category_news = [news for news in homepage_news if news.get('category') == category_name]
            if len(category_news) > target_count - len(all_news):
                category_news = category_news[:target_count - len(all_news)]

            all_news.extend(category_news)
            print(f"策略2完成: 新增 {len(category_news)} 条新闻")
            print(f"累计: {len(all_news)}/{target_count}")

        print(f"\n栏目 {category_name} 爬取完成，共获取 {len(all_news)} 条新闻")
        return all_news

    def crawl_all_categories_enhanced(self):
        """增强版爬取所有栏目"""
        # 先清理旧文件
        self.cleanup_old_files()

        categories = {
            '智能': 'https://tech.163.com/smart/',
            '互联网': 'https://tech.163.com/internet/',
            '5G': 'https://tech.163.com/5g/',
            '通信': 'https://tech.163.com/telecom/',
            '科技科普': 'https://tech.163.com/special/techscience/',
            '手机': 'https://mobile.163.com/',
            '数码': 'https://tech.163.com/special/S1554800475317/',
            '家居': 'https://hea.163.com/',
            '元宇宙': 'https://tech.163.com/special/metaverse_2022/'
        }

        # 调整目标数量，基于翻页能力重新分配
        target_counts = {
            '数码': 300,  # 数码栏目已经有400条，适当降低目标
            '手机': 300,
            '互联网': 400,  # 互联网栏目翻20页，提高目标
            '智能': 400,  # 智能栏目翻20页，提高目标
            '科技科普': 200,
            '5G': 200,
            '通信': 200,
            '家居': 150,
            '元宇宙': 150
        }

        all_data = []

        # 按目标数量从大到小排序，先爬取数据量大的栏目
        sorted_categories = sorted(categories.items(),
                                   key=lambda x: target_counts.get(x[0], 200),
                                   reverse=True)

        for category_name, category_url in sorted_categories:
            try:
                print(f"\n{'#' * 60}")
                print(f"开始处理栏目: {category_name} (目标: {target_counts.get(category_name, 200)}条)")
                print(f"翻页设置: {20 if category_name in ['互联网', '智能'] else 10}页")
                print(f"{'#' * 60}")

                target_count = target_counts.get(category_name, 200)
                category_data = self.crawl_category_with_multiple_strategies(
                    category_url, category_name, target_count)

                all_data.extend(category_data)
                print(f"✓ 栏目 {category_name} 完成，当前总计: {len(all_data)} 条")

                # 进度统计
                current_total = len(all_data)
                if current_total >= 2000:
                    print(f"🎉 已达到目标数据量: {current_total} 条")
                else:
                    print(f"📊 当前总计: {current_total} 条，还需 {2000 - current_total} 条")

                print("栏目间休息...")
                time.sleep(10)

            except Exception as e:
                print(f"✗ 爬取栏目 {category_name} 时出错: {e}")
                import traceback
                traceback.print_exc()
                continue

        self.data = all_data
        return all_data

    def save_to_excel(self, filename=None):
        """保存数据到Excel文件"""
        if not self.data:
            print("没有数据可保存")
            return False

        if not filename:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f'网易科技新闻数据_{timestamp}.xlsx'

        try:
            # 检查文件是否已存在或被占用
            if os.path.exists(filename):
                try:
                    # 尝试重命名原文件作为备份
                    backup_name = f"{filename}.backup_{timestamp}"
                    os.rename(filename, backup_name)
                    print(f"原文件已备份为: {backup_name}")
                except Exception as e:
                    print(f"无法备份原文件 {filename}: {e}")

            df = pd.DataFrame(self.data)

            column_order = ['category', 'title', 'publish_time', 'crawl_time', 'url', 'content', 'content_length']
            existing_columns = [col for col in column_order if col in df.columns]
            df = df[existing_columns]

            # 使用不同的引擎尝试保存
            try:
                df.to_excel(filename, index=False, engine='openpyxl')
            except Exception as e:
                print(f"使用openpyxl引擎失败: {e}，尝试使用xlsxwriter引擎")
                try:
                    df.to_excel(filename, index=False, engine='xlsxwriter')
                except Exception as e2:
                    print(f"使用xlsxwriter引擎也失败: {e2}，尝试使用默认引擎")
                    df.to_excel(filename, index=False)

            print(f"数据已保存到: {filename}")
            print(f"总共保存了 {len(self.data)} 条新闻")

            if 'category' in df.columns:
                category_stats = df['category'].value_counts()
                print("\n各栏目数据统计:")
                for category, count in category_stats.items():
                    print(f"  {category}: {count} 条")

            if 'content_length' in df.columns:
                avg_length = df['content_length'].mean()
                print(f"\n内容平均长度: {avg_length:.0f} 字符")
                print(f"内容少于100字符: {len(df[df['content_length'] < 100])} 条")

            return True

        except Exception as e:
            print(f"保存Excel文件时出错: {e}")
            # 尝试其他文件名
            try:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                alt_filename = f'网易科技新闻数据_备用_{timestamp}.xlsx'
                print(f"尝试使用备用文件名保存: {alt_filename}")
                df.to_excel(alt_filename, index=False, engine='openpyxl')
                print(f"数据已成功保存到备用文件: {alt_filename}")
                return True
            except Exception as e2:
                print(f"备用文件名保存也失败: {e2}")
                import traceback
                traceback.print_exc()
                return False


def main():
    """主函数"""
    print("开始爬取网易科技新闻...")
    print("使用策略: 多页爬取 + 翻页机制 + 首页补充")
    print("特别设置: 互联网和智能栏目翻20页")

    spider = NetEaseTechSpider()

    try:
        all_data = spider.crawl_all_categories_enhanced()

        if all_data:
            # 使用时间戳文件名避免权限冲突
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f'网易科技新闻数据_{timestamp}.xlsx'

            success = spider.save_to_excel(filename)

            if success:
                print("\n🎉 爬取完成！")
                print(f"📊 总共获取了 {len(all_data)} 条新闻数据")

                if spider.data:
                    df = pd.DataFrame(spider.data)
                    category_stats = df['category'].value_counts()
                    print("\n📈 详细数据统计:")
                    for category, count in category_stats.items():
                        print(f"  {category}: {count} 条")

                    total = len(spider.data)

            else:
                print("❌ 保存文件时出现问题")
        else:
            print("❌ 没有获取到任何数据")

    except KeyboardInterrupt:
        print("\n用户中断爬取")
        if spider.data:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f'网易科技新闻数据_中断_{timestamp}.xlsx'
            spider.save_to_excel(filename)
    except Exception as e:
        print(f"❌ 爬取过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        if spider.data:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f'网易科技新闻数据_错误_{timestamp}.xlsx'
            spider.save_to_excel(filename)


if __name__ == "__main__":
    main()