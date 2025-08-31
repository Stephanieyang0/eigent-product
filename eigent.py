
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import Counter
import jieba  
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# 加载数据
df = pd.read_csv('/Users/stephi/Desktop/cleaned_usecase_0825.csv', parse_dates=['created_at', 'updated_at', 'deleted_at'])

# 数据清洗函数（改进版）
def clean_data_improved(df):
    df_clean = df.copy()
    
    # 去除完全重复行
    df_clean = df_clean.drop_duplicates()
    
    # 更精准的无意义查询识别
    meaningless_patterns = [
        r'^\s*hi\s*$', r'^\s*hello\s*$', r'^\s*你好\s*$', r'^\s*hey\s*$',
        r'^\s*test\s*$', r'^\s*testing\s*$', r'^\s*hello world\s*$',
        r'^\s*who are you\s*$', r'^\s*你是谁\s*$'
    ]
    
    df_clean['is_meaningless'] = df_clean['question'].apply(
        lambda x: any(re.match(pattern, str(x).lower().strip()) for pattern in meaningless_patterns)
        if pd.notna(x) else True
    )
    
    # 去除无意义查询和空值
    df_clean = df_clean[~df_clean['is_meaningless']]
    df_clean = df_clean.dropna(subset=['question'])
    
    
    return df_clean.reset_index(drop=True)

df_clean = clean_data_improved(df)
print(f"清洗后数据量: {len(df_clean)}")

# 改进的分类系统 - 多标签分类
def enhanced_task_classification(text):
    """改进的任务分类系统，支持多标签"""
    if not isinstance(text, str):
        return ['other']
    
    text_lower = text.lower()
    categories = []
    
    # 更精细的分类规则
    classification_rules = [
        # 文件管理
        ('file_management', [
            r'file', r'folder', r'directory', r'document', r'文档', r'文件', 
            r'文件夹', r'整理', r'搜索', r'查找', r'下载', r'重复', r'local',
            r'桌面', r'download', r'clean.*file', r'organize.*file'
        ]),
        
        # 网络调研
        ('web_research', [
            r'search', r'research', r'find.*online', r'web', r'internet', 
            r'搜索', r'调研', r'上网', r'浏览', r'查找.*网上', r'analyze.*website',
            r'market.*research', r'competitor.*analysis'
        ]),
        
        # 数据分析
        ('data_analysis', [
            r'analyze', r'analysis', r'data', r'统计', r'分析', r'报表', 
            r'报告', r'visualization', r'图表', r'excel', r'spreadsheet',
            r'trend', r'pattern', r'insight', r'summary.*data'
        ]),
        
        # 内容创作
        ('content_creation', [
            r'create', r'write', r'generate', r'make', r'design', r'创作', 
            r'生成', r'制作', r'设计', r'写', r'创建', r'content', r'article',
            r'report', r'presentation', r'slide', r'ppt', r'documentation'
        ]),
        
        # 代码开发
        ('code_development', [
            r'code', r'program', r'script', r'develop', r'build', r'代码', 
            r'编程', r'开发', r'脚本', r'python', r'java', r'javascript',
            r'react', r'app', r'application', r'software', r'website'
        ]),
        
        # 商业工作流
        ('business_workflow', [
            r'business', r'workflow', r'process', r'automate', r'商业', 
            r'工作流', r'自动化', r'流程', r'operation', r'efficiency',
            r'productivity', r'streamline', r'optimize'
        ]),
        
        # 教育培训
        ('education_learning', [
            r'learn', r'study', r'teach', r'education', r'course', r'学习', 
            r'教育', r'课程', r'教学', r'tutorial', r'guide', r'explain',
            r'concept', r'knowledge', r'training'
        ]),
        
        # 旅行规划
        ('travel_planning', [
            r'travel', r'trip', r'hotel', r'flight', r'行程', r'旅行', 
            r'旅游', r'酒店', r'机票', r'itinerary', r'vacation', r'booking',
            r'accommodation', r'destination'
        ]),
        
        # 产品研究
        ('product_research', [
            r'product', r'compare', r'price', r'review', r'产品', r'比较', 
            r'价格', r'评测', r'market', r'competitor', r'feature', r'specification',
            r'benchmark', r'evaluation'
        ]),
        
        # 个人助理
        ('personal_assistance', [
            r'remind', r'schedule', r'plan', r'提醒', r'计划', r'安排', 
            r'日程', r'assistant', r'help', r'support', r'organize', r'manage',
            r'todo', r'task', r'calendar'
        ]),
        
        # 技术咨询
        ('technical_consulting', [
            r'how.*to', r'怎么', r'如何', r'解决', r'solution', r'problem',
            r'issue', r'fix', r'repair', r'troubleshoot', r'debug', r'error',
            r'config', r'setup', r'install'
        ]),
        
        # 创意设计
        ('creative_design', [
            r'design', r'logo', r'brand', r'image', r'graphic', r'设计',
            r'创意', r'艺术', r'视觉', r'美观', r'ui', r'ux', r'interface',
            r'layout', r'typography', r'color'
        ])
    ]
    
    for category, patterns in classification_rules:
        for pattern in patterns:
            if re.search(pattern, text_lower):
                categories.append(category)
                break  # 找到一个模式就跳出
    
    # 如果没有匹配到任何类别，尝试基于关键词频率
    if not categories:
        words = re.findall(r'\w+', text_lower)
        word_freq = Counter(words)
        
        # 基于常见关键词的启发式分类
        if any(word in word_freq for word in ['data', 'analyze', 'report']):
            categories.append('data_analysis')
        elif any(word in word_freq for word in ['create', 'write', 'generate']):
            categories.append('content_creation')
        elif any(word in word_freq for word in ['file', 'folder', 'document']):
            categories.append('file_management')
        elif any(word in word_freq for word in ['search', 'find', 'research']):
            categories.append('web_research')
        else:
            categories.append('other')
    
    return categories

# 应用改进的分类
df_clean['task_categories'] = df_clean['question'].apply(enhanced_task_classification)

# 展开多标签分类
all_categories = []
for categories in df_clean['task_categories']:
    all_categories.extend(categories)

category_freq = Counter(all_categories)
print("改进后的任务类别分布:")
for category, count in category_freq.most_common():
    print(f"{category}: {count}")

# 可视化
plt.figure(figsize=(12, 8))
categories, counts = zip(*category_freq.most_common())
plt.bar(categories, counts)
plt.title('Enhanced Task Category Distribution')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 使用TF-IDF和聚类进行自动分类
def auto_classify_with_clustering(df, n_clusters=5):
    """使用聚类进行自动分类"""
    # 准备文本数据
    texts = df['question'].fillna('').astype(str).tolist()
    
    # 创建TF-IDF向量
    vectorizer = TfidfVectorizer(
        max_features=1000,
        stop_words=['the', 'and', 'is', 'in', 'to', 'of', 'for', 'on', 'with', 'a', 'an'],
        min_df=2,
        max_df=0.8
    )
    
    tfidf_matrix = vectorizer.fit_transform(texts)
    
    # 使用K-means聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=5)
    clusters = kmeans.fit_predict(tfidf_matrix)
    
    # 为每个聚类分配标签
    cluster_keywords = {}
    feature_names = vectorizer.get_feature_names_out()
    
    for i in range(n_clusters):
        cluster_indices = np.where(clusters == i)[0]
        if len(cluster_indices) > 0:
            # 获取该聚类的中心向量
            center = kmeans.cluster_centers_[i]
            # 获取最重要的特征词
            top_features = center.argsort()[-10:][::-1]
            top_keywords = [feature_names[idx] for idx in top_features]
            cluster_keywords[i] = top_keywords
    
    # 基于关键词为聚类命名
    cluster_names = {}
    for cluster_id, keywords in cluster_keywords.items():
        if any(kw in keywords for kw in ['file', 'folder', 'document']):
            cluster_names[cluster_id] = 'file_management'
        elif any(kw in keywords for kw in ['search', 'research', 'find']):
            cluster_names[cluster_id] = 'web_research'
        elif any(kw in keywords for kw in ['data', 'analyze', 'report']):
            cluster_names[cluster_id] = 'data_analysis'
        elif any(kw in keywords for kw in ['create', 'write', 'generate']):
            cluster_names[cluster_id] = 'content_creation'
        elif any(kw in keywords for kw in ['code', 'program', 'script']):
            cluster_names[cluster_id] = 'code_development'
        else:
            cluster_names[cluster_id] = f'cluster_{cluster_id}'
    
    return clusters, cluster_names, cluster_keywords

# 应用聚类分类
clusters, cluster_names, cluster_keywords = auto_classify_with_clustering(df_clean)
df_clean['cluster_label'] = clusters
df_clean['cluster_name'] = df_clean['cluster_label'].map(cluster_names)

print("\n聚类分析结果:")
print(df_clean['cluster_name'].value_counts())

# 可视化聚类结果
plt.figure(figsize=(12, 6))
cluster_counts = df_clean['cluster_name'].value_counts()
plt.bar(cluster_counts.index, cluster_counts.values)
plt.title('Cluster-based Classification')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 显示每个聚类的关键词
print("\n各聚类的关键词:")
for cluster_id, keywords in cluster_keywords.items():
    print(f"Cluster {cluster_id} ({cluster_names[cluster_id]}): {', '.join(keywords[:5])}")

# 改进的能力分析
def enhanced_capability_analysis(text):
    """改进的能力需求分析"""
    if not isinstance(text, str):
        return []
    
    text_lower = text.lower()
    capabilities = []
    
    capability_patterns = [
        # 浏览器能力
        ('browser', [
            r'search', r'research', r'web', r'internet', r'online', 
            r'搜索', r'上网', r'浏览', r'website', r'webpage'
        ]),
        
        # 终端能力
        ('terminal', [
            r'run', r'execute', r'command', r'terminal', r'cli', 
            r'命令', r'终端', r'script', r'python', r'code'
        ]),
        
        # 文档处理
        ('document', [
            r'read', r'write', r'edit', r'document', r'pdf', 
            r'word', r'excel', r'文档', r'文件', r'text'
        ]),
        
        # 长上下文
        ('long_context', [
            r'long', r'large', r'comprehensive', r'detailed', r'复杂',
            r'详细', r'深入', r'extensive', r'thorough', r'analysis'
        ]),
        
        # 本地文件操作
        ('local_file', [
            r'local', r'file', r'folder', r'directory', r'本地',
            r'文件', r'文件夹', r'desktop', r'download', r'path'
        ]),
        
        # MCP能力
        ('mcp', [
            r'mcp', r'protocol', r'context', r'model', r'api',
            r'integration', r'connect', r'interface'
        ]),
        
        # 计算能力
        ('calculation', [
            r'calculate', r'compute', r'math', r'number', r'计算',
            r'数学', r'统计', r'analyze', r'process', r'algorithm'
        ]),
        
        # 创意能力
        ('creative', [
            r'create', r'generate', r'design', r'write', r'创作',
            r'生成', r'设计', r'写', r'innovate', r'idea'
        ]),
        
        # 数据分析能力
        ('data_processing', [
            r'data', r'analyze', r'process', r'extract', r'数据',
            r'分析', r'处理', r'transform', r'clean', r'organize'
        ])
    ]
    
    for capability, patterns in capability_patterns:
        for pattern in patterns:
            if re.search(pattern, text_lower):
                capabilities.append(capability)
                break
    
    return capabilities

# 应用改进的能力分析
df_clean['capabilities'] = df_clean['question'].apply(enhanced_capability_analysis)

# 分析能力频率
all_capabilities = [cap for sublist in df_clean['capabilities'] for cap in sublist]
capability_freq = Counter(all_capabilities)

print("\n改进后的能力需求分布:")
for capability, count in capability_freq.most_common():
    print(f"{capability}: {count}")

# 可视化能力需求
plt.figure(figsize=(12, 6))
capabilities, counts = zip(*capability_freq.most_common())
plt.bar(capabilities, counts)
plt.title('Enhanced Capability Requirements')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 保存最终结果
df_clean.to_csv('enhanced_classification_results.csv', index=False, encoding='utf-8-sig')
print("\n改进的分类结果已保存为 'enhanced_classification_results.csv'")

# 生成详细的分析报告
def generate_analysis_report(df):
    """生成详细的分析报告"""
    report = {
        'total_queries': len(df),
        'category_distribution': dict(df['cluster_name'].value_counts()),
        'capability_distribution': dict(capability_freq),
        'avg_capabilities_per_query': np.mean([len(caps) for caps in df['capabilities']]),
        'most_common_capability_combinations': Counter(
            [tuple(sorted(caps)) for caps in df['capabilities'] if caps]
        ).most_common(10)
    }
    
    print("=" * 50)
    print("AI任务分析报告")
    print("=" * 50)
    print(f"总查询数量: {report['total_queries']}")
    print(f"平均每个查询需要的能力数量: {report['avg_capabilities_per_query']:.2f}")
    
    print("\n任务类别分布:")
    for category, count in report['category_distribution'].items():
        percentage = (count / report['total_queries']) * 100
        print(f"  {category}: {count} ({percentage:.1f}%)")
    
    print("\n能力需求分布:")
    for capability, count in report['capability_distribution'].items():
        percentage = (count / report['total_queries']) * 100
        print(f"  {capability}: {count} ({percentage:.1f}%)")
    
    print("\n最常见的能力组合:")
    for combo, count in report['most_common_capability_combinations']:
        print(f"  {combo}: {count}")

generate_analysis_report(df_clean)


# import seaborn as sns
# import plotly.express as px
# import plotly.graph_objects as go
# from plotly.subplots import make_subplots
# from wordcloud import WordCloud
# from collections import Counter
# import re
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.cluster import KMeans
# import warnings
# warnings.filterwarnings('ignore')

# # 加载数据
# df = pd.read_csv('/Users/stephi/Desktop/cleaned_usecase_0825.csv', parse_dates=['created_at', 'updated_at', 'deleted_at'])

# # 数据清洗函数（改进版）
# def clean_data_improved(df):
#     df_clean = df.copy()
    
#     # 去除完全重复行
#     df_clean = df_clean.drop_duplicates()
    
#     # 更精准的无意义查询识别
#     meaningless_patterns = [
#         r'^\s*hi\s*$', r'^\s*hello\s*$', r'^\s*你好\s*$', r'^\s*hey\s*$',
#         r'^\s*test\s*$', r'^\s*testing\s*$', r'^\s*hello world\s*$',
#         r'^\s*who are you\s*$', r'^\s*你是谁\s*$'
#     ]
    
#     df_clean['is_meaningless'] = df_clean['question'].apply(
#         lambda x: any(re.match(pattern, str(x).lower().strip()) for pattern in meaningless_patterns)
#         if pd.notna(x) else True
#     )
    
#     # 去除无意义查询和空值
#     df_clean = df_clean[~df_clean['is_meaningless']]
#     df_clean = df_clean.dropna(subset=['question'])
    
#     return df_clean.reset_index(drop=True)

# df_clean = clean_data_improved(df)
# print(f"清洗后数据量: {len(df_clean)}")

# # 改进的分类系统 - 多标签分类
# def enhanced_task_classification(text):
#     """改进的任务分类系统，支持多标签"""
#     if not isinstance(text, str):
#         return ['other']
    
#     text_lower = text.lower()
#     categories = []
    
#     # 更精细的分类规则
#     classification_rules = [
#         # 文件管理
#         ('file_management', [
#             r'file', r'folder', r'directory', r'document', r'文档', r'文件', 
#             r'文件夹', r'整理', r'搜索', r'查找', r'下载', r'重复', r'local',
#             r'桌面', r'download', r'clean.*file', r'organize.*file'
#         ]),
        
#         # 网络调研
#         ('web_research', [
#             r'search', r'research', r'find.*online', r'web', r'internet', 
#             r'搜索', r'调研', r'上网', r'浏览', r'查找.*网上', r'analyze.*website',
#             r'market.*research', r'competitor.*analysis'
#         ]),
        
#         # 数据分析
#         ('data_analysis', [
#             r'analyze', r'analysis', r'data', r'统计', r'分析', r'报表', 
#             r'报告', r'visualization', r'图表', r'excel', r'spreadsheet',
#             r'trend', r'pattern', r'insight', r'summary.*data'
#         ]),
        
#         # 内容创作
#         ('content_creation', [
#             r'create', r'write', r'generate', r'make', r'design', r'创作', 
#             r'生成', r'制作', r'设计', r'写', r'创建', r'content', r'article',
#             r'report', r'presentation', r'slide', r'ppt', r'documentation'
#         ]),
        
#         # 代码开发
#         ('code_development', [
#             r'code', r'program', r'script', r'develop', r'build', r'代码', 
#             r'编程', r'开发', r'脚本', r'python', r'java', r'javascript',
#             r'react', r'app', r'application', r'software', r'website'
#         ]),
        
#         # 商业工作流
#         ('business_workflow', [
#             r'business', r'workflow', r'process', r'automate', r'商业', 
#             r'工作流', r'自动化', r'流程', r'operation', r'efficiency',
#             r'productivity', r'streamline', r'optimize'
#         ]),
        
#         # 教育培训
#         ('education_learning', [
#             r'learn', r'study', r'teach', r'education', r'course', r'学习', 
#             r'教育', r'课程', r'教学', r'tutorial', r'guide', r'explain',
#             r'concept', r'knowledge', r'training'
#         ]),
        
#         # 旅行规划
#         ('travel_planning', [
#             r'travel', r'trip', r'hotel', r'flight', r'行程', r'旅行', 
#             r'旅游', r'酒店', r'机票', r'itinerary', r'vacation', r'booking',
#             r'accommodation', r'destination'
#         ]),
        
#         # 产品研究
#         ('product_research', [
#             r'product', r'compare', r'price', r'review', r'产品', r'比较', 
#             r'价格', r'评测', r'market', r'competitor', r'feature', r'specification',
#             r'benchmark', r'evaluation'
#         ]),
        
#         # 个人助理
#         ('personal_assistance', [
#             r'remind', r'schedule', r'plan', r'提醒', r'计划', r'安排', 
#             r'日程', r'assistant', r'help', r'support', r'organize', r'manage',
#             r'todo', r'task', r'calendar'
#         ]),
        
#         # 技术咨询
#         ('technical_consulting', [
#             r'how.*to', r'怎么', r'如何', r'解决', r'solution', r'problem',
#             r'issue', r'fix', r'repair', r'troubleshoot', r'debug', r'error',
#             r'config', r'setup', r'install'
#         ]),
        
#         # 创意设计
#         ('creative_design', [
#             r'design', r'logo', r'brand', r'image', r'graphic', r'设计',
#             r'创意', r'艺术', r'视觉', r'美观', r'ui', r'ux', r'interface',
#             r'layout', r'typography', r'color'
#         ])
#     ]
    
#     for category, patterns in classification_rules:
#         for pattern in patterns:
#             if re.search(pattern, text_lower):
#                 categories.append(category)
#                 break
    
#     # 如果没有匹配到任何类别，尝试基于关键词频率
#     if not categories:
#         words = re.findall(r'\w+', text_lower)
#         word_freq = Counter(words)
        
#         # 基于常见关键词的启发式分类
#         if any(word in word_freq for word in ['data', 'analyze', 'report']):
#             categories.append('data_analysis')
#         elif any(word in word_freq for word in ['create', 'write', 'generate']):
#             categories.append('content_creation')
#         elif any(word in word_freq for word in ['file', 'folder', 'document']):
#             categories.append('file_management')
#         elif any(word in word_freq for word in ['search', 'find', 'research']):
#             categories.append('web_research')
#         else:
#             categories.append('other')
    
#     return categories

# # 应用改进的分类
# df_clean['task_categories'] = df_clean['question'].apply(enhanced_task_classification)

# # 获取主要任务类别（用于可视化）
# df_clean['primary_category'] = df_clean['task_categories'].apply(
#     lambda x: x[0] if x else 'other'
# )

# # 改进的能力分析
# def enhanced_capability_analysis(text):
#     """改进的能力需求分析"""
#     if not isinstance(text, str):
#         return []
    
#     text_lower = text.lower()
#     capabilities = []
    
#     capability_patterns = [
#         ('browser', [r'search', r'research', r'web', r'internet', r'online']),
#         ('terminal', [r'run', r'execute', r'command', r'terminal', r'cli']),
#         ('document', [r'read', r'write', r'edit', r'document', r'pdf']),
#         ('long_context', [r'long', r'large', r'comprehensive', r'detailed']),
#         ('local_file', [r'local', r'file', r'folder', r'directory']),
#         ('calculation', [r'calculate', r'compute', r'math', r'number']),
#         ('creative', [r'create', r'generate', r'design', r'write']),
#         ('data_processing', [r'data', r'analyze', r'process', r'extract'])
#     ]
    
#     for capability, patterns in capability_patterns:
#         for pattern in patterns:
#             if re.search(pattern, text_lower):
#                 capabilities.append(capability)
#                 break
    
#     return capabilities

# # 应用改进的能力分析
# df_clean['capabilities'] = df_clean['question'].apply(enhanced_capability_analysis)
# df_clean['num_capabilities'] = df_clean['capabilities'].apply(len)

# # 创建复杂度评估
# def assess_complexity(text):
#     """评估任务复杂度"""
#     if not isinstance(text, str):
#         return 'low'
    
#     text_lower = text.lower()
#     word_count = len(text_lower.split())
    
#     complexity_indicators = [
#         'analyze', 'research', 'create', 'develop', 'build', 'generate',
#         'comprehensive', 'detailed', 'complex', 'multiple'
#     ]
    
#     has_complex_indicator = any(indicator in text_lower for indicator in complexity_indicators)
    
#     if word_count > 50 or has_complex_indicator:
#         return 'high'
#     elif word_count > 20:
#         return 'medium'
#     else:
#         return 'low'

# df_clean['complexity'] = df_clean['question'].apply(assess_complexity)

# # 创建可视化数据
# print("开始生成可视化图表...")

# # 1. 任务类别分布 - 环形图
# category_counts = df_clean['primary_category'].value_counts()
# fig1 = px.pie(
#     values=category_counts.values,
#     names=category_counts.index,
#     title='任务类别分布',
#     hole=0.5,
#     color_discrete_sequence=px.colors.qualitative.Set3
# )
# fig1.update_traces(textposition='inside', textinfo='percent+label')
# fig1.show()

# # 2. 能力需求旭日图
# all_capabilities = [cap for sublist in df_clean['capabilities'] for cap in sublist]
# capability_freq = Counter(all_capabilities)

# fig2 = px.sunburst(
#     names=list(capability_freq.keys()),
#     parents=[''] * len(capability_freq),
#     values=list(capability_freq.values()),
#     title='AI能力需求分析',
#     color=list(capability_freq.values()),
#     color_continuous_scale='Blues'
# )
# fig2.show()

# # 3. 复杂度分布
# complexity_counts = df_clean['complexity'].value_counts()
# fig3 = px.bar(
#     x=complexity_counts.index,
#     y=complexity_counts.values,
#     title='任务复杂度分布',
#     color=complexity_counts.index,
#     color_discrete_sequence=['#FF6B6B', '#4ECDC4', '#45B7D1'],
#     labels={'x': '复杂度', 'y': '任务数量'}
# )
# fig3.show()

# # 4. 能力组合热力图
# capabilities_list = sorted(set(all_capabilities))
# combo_matrix = pd.DataFrame(0, index=capabilities_list, columns=capabilities_list)

# for caps in df_clean['capabilities']:
#     for i in range(len(caps)):
#         for j in range(i + 1, len(caps)):
#             combo_matrix.loc[caps[i], caps[j]] += 1
#             combo_matrix.loc[caps[j], caps[i]] += 1

# fig4 = px.imshow(
#     combo_matrix,
#     text_auto=True,
#     aspect="auto",
#     title='能力组合热力图',
#     color_continuous_scale='Blues',
#     labels=dict(x="能力2", y="能力1", color="组合次数")
# )
# fig4.show()

# # 5. 任务类别 vs 能力数量
# category_capability = df_clean.groupby('primary_category')['num_capabilities'].mean().reset_index()
# fig5 = px.bar(
#     category_capability,
#     x='primary_category',
#     y='num_capabilities',
#     title='各任务类别的平均能力需求数量',
#     color='primary_category',
#     color_discrete_sequence=px.colors.qualitative.Set3,
#     labels={'primary_category': '任务类别', 'num_capabilities': '平均能力数量'}
# )
# fig5.update_layout(xaxis_tickangle=45)
# fig5.show()

# # 6. 复杂度 vs 能力数量
# complexity_capability = df_clean.groupby('complexity')['num_capabilities'].mean().reset_index()
# fig6 = px.bar(
#     complexity_capability,
#     x='complexity',
#     y='num_capabilities',
#     title='不同复杂度的平均能力需求',
#     color='complexity',
#     color_discrete_sequence=['#FF6B6B', '#4ECDC4', '#45B7D1'],
#     labels={'complexity': '复杂度', 'num_capabilities': '平均能力数量'}
# )
# fig6.show()

# # 7. 词云图
# if 'question' in df_clean.columns:
#     text = ' '.join(df_clean['question'].dropna().astype(str))
#     wordcloud = WordCloud(
#         width=800, 
#         height=400, 
#         background_color='white',
#         colormap='viridis',
#         max_words=100
#     ).generate(text)
    
#     plt.figure(figsize=(12, 6))
#     plt.imshow(wordcloud, interpolation='bilinear')
#     plt.axis('off')
#     plt.title('任务关键词词云', fontsize=16, pad=20)
#     plt.tight_layout()
#     plt.show()

# # 8. 综合仪表板
# fig8 = make_subplots(
#     rows=2, cols=2,
#     specs=[[{"type": "pie"}, {"type": "bar"}],
#            [{"type": "bar"}, {"type": "heatmap"}]],
#     subplot_titles=(
#         '任务类别分布', '复杂度分布',
#         '各类别平均能力需求', '能力组合热力图'
#     )
# )

# # 子图1: 任务类别环形图
# fig8.add_trace(go.Pie(
#     labels=category_counts.index,
#     values=category_counts.values,
#     hole=0.5,
#     name="任务类别",
#     marker_colors=px.colors.qualitative.Set3
# ), 1, 1)

# # 子图2: 复杂度分布
# fig8.add_trace(go.Bar(
#     x=complexity_counts.index,
#     y=complexity_counts.values,
#     name="复杂度",
#     marker_color=['#FF6B6B', '#4ECDC4', '#45B7D1']
# ), 1, 2)

# # 子图3: 各类别平均能力需求
# fig8.add_trace(go.Bar(
#     x=category_capability['primary_category'],
#     y=category_capability['num_capabilities'],
#     name="能力需求",
#     marker_color=px.colors.qualitative.Set3
# ), 2, 1)

# # 子图4: 能力组合热力图
# fig8.add_trace(go.Heatmap(
#     z=combo_matrix.values,
#     x=combo_matrix.columns,
#     y=combo_matrix.index,
#     colorscale='Blues',
#     showscale=True,
#     name="能力组合"
# ), 2, 2)

# fig8.update_layout(
#     title_text='AI任务分析综合仪表板',
#     height=800,
#     showlegend=False,
#     template='plotly_white'
# )
# fig8.show()

# # 生成统计报告
# print("=" * 60)
# print("AI任务分析统计报告")
# print("=" * 60)
# print(f"总有效查询数量: {len(df_clean)}")
# print(f"任务类别数量: {len(category_counts)}")
# print(f"平均每个任务需要的能力数量: {df_clean['num_capabilities'].mean():.2f}")

# print("\n前5个最常见任务类别:")
# for category, count in category_counts.head(5).items():
#     percentage = (count / len(df_clean)) * 100
#     print(f"  {category}: {count} ({percentage:.1f}%)")

# print("\n能力需求分布:")
# for capability, count in capability_freq.most_common():
#     percentage = (count / len(df_clean)) * 100
#     print(f"  {capability}: {count} ({percentage:.1f}%)")

# print("\n复杂度分布:")
# for complexity, count in complexity_counts.items():
#     percentage = (count / len(df_clean)) * 100
#     print(f"  {complexity}: {count} ({percentage:.1f}%)")

# # 保存处理后的数据
# df_clean.to_csv('visualization_ready_data.csv', index=False, encoding='utf-8-sig')
# print(f"\n处理后的数据已保存为 'visualization_ready_data.csv'")

# print("\n所有可视化图表生成完成！")

# df_clean.to_csv('/Users/stephi/Desktop/cleaned_data_improved.csv', index=False, encoding='utf-8-sig')
# print("数据已保存到桌面")
