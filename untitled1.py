# 导入核心库
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


import geopandas as gpd
import pysal as ps
from esda.moran import Moran, Moran_Local
from splot.esda import moran_scatterplot, lisa_cluster


from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.metrics import silhouette_score, classification_report, roc_auc_score
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage


import libpysal
from spreg import OLS, ML_Lag, ML_Error


import networkx as nx


plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.figsize'] = (12, 8)


df = pd.read_excel('大湾区数据要素流动数据.xlsx', sheet_name='面板数据')

spatial_weights = pd.read_excel('大湾区数据要素流动数据.xlsx', sheet_name='空间权重矩阵', index_col=0)

od_matrix = pd.read_excel('大湾区数据要素流动数据.xlsx', sheet_name='OD矩阵', index_col=0)


print("数据维度：", df.shape)
print("缺失值统计：\n", df.isnull().sum()[df.isnull().sum()>0])
print("数据描述性统计：\n", df.describe().T.round(2))



from fancyimpute import IterativeImputer
imputer = IterativeImputer(max_iter=10, random_state=42)
df_imputed = pd.DataFrame(
    imputer.fit_transform(df.select_dtypes(include=['float64', 'int64'])),
    columns=df.select_dtypes(include=['float64', 'int64']).columns
)

df_imputed[['城市', '年份']] = df[['城市', '年份']].reset_index(drop=True)


def detect_outliers(df_col):
    """Grubbs检验+孤立森林检测异常值"""
    z_scores = np.abs(stats.zscore(df_col))
    grubbs_outliers = z_scores > 3  
    
    from sklearn.ensemble import IsolationForest
    iso = IsolationForest(contamination=0.05, random_state=42)
    iso_outliers = iso.fit_predict(df_col.values.reshape(-1,1)) == -1

    outliers = np.logical_or(grubbs_outliers, iso_outliers)
    return outliers


for col in df_imputed.select_dtypes(include=['float64', 'int64']).columns:
    outliers = detect_outliers(df_imputed[col])
    df_imputed.loc[outliers, col] = df_imputed[col].median()


scaler = StandardScaler()
numeric_cols = df_imputed.select_dtypes(include=['float64', 'int64']).columns
df_scaled = pd.DataFrame(
    scaler.fit_transform(df_imputed[numeric_cols]),
    columns=numeric_cols
)
df_scaled[['城市', '年份']] = df_imputed[['城市', '年份']]

df_scaled.to_excel('预处理后数据.xlsx', index=False)
print("数据预处理完成！")


time_trend = df_scaled.groupby('年份')[['跨境数据传输总量', '数据交易额', '5G基站数量', '研发经费投入']].mean()


fig, ax = plt.subplots(2, 2, figsize=(16, 10))
time_trend['跨境数据传输总量'].plot(ax=ax[0,0], marker='o', title='跨境数据传输总量时间趋势')
time_trend['数据交易额'].plot(ax=ax[0,1], marker='s', title='数据交易额时间趋势', color='orange')
time_trend['5G基站数量'].plot(ax=ax[1,0], marker='^', title='5G基站数量时间趋势', color='green')
time_trend['研发经费投入'].plot(ax=ax[1,1], marker='*', title='研发经费投入时间趋势', color='red')
plt.tight_layout()
plt.savefig('时间趋势图.png', dpi=300, bbox_inches='tight')
plt.show()


df_2023 = df_scaled[df_scaled['年份']==2023]
spatial_dist = df_2023[['城市', '跨境数据传输总量', '数据流动发展指数']].set_index('城市')

spatial_dist.plot(kind='bar', figsize=(14, 7), title='2023年大湾区数据流动核心指标空间分布')
plt.ylabel('标准化值')
plt.xticks(rotation=45)
plt.savefig('空间分布柱状图.png', dpi=300, bbox_inches='tight')
plt.show()


corr_matrix = df_scaled[numeric_cols].corr()

import seaborn as sns
plt.figure(figsize=(16, 12))
sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', vmin=-1, vmax=1, fmt='.2f')
plt.title('指标相关性热力图')
plt.savefig('相关性热力图.png', dpi=300, bbox_inches='tight')
plt.show()

moran_index = Moran(
    df_2023['数据流动发展指数'].values,
    libpysal.weights.full(spatial_weights.values)[0]
)
print(f"全局Moran's I值：{moran_index.I:.4f}, P值：{moran_index.p_sim:.4f}")

lisa = Moran_Local(
    df_2023['数据流动发展指数'].values,
    libpysal.weights.full(spatial_weights.values)[0]
)

fig, ax = plt.subplots(figsize=(10, 8))
lisa_cluster(lisa, df_2023['城市'], ax=ax, p=0.05)
plt.title('数据流动发展指数LISA集聚图（2023）')
plt.savefig('LISA集聚图.png', dpi=300, bbox_inches='tight')
plt.show()


pca_data = df_scaled[['跨境数据传输总量', '数据交易额', '5G基站密度', '研发经费投入', '数字经济产值']]

from factor_analyzer import KaiserMeyerOlkin
kmo = KaiserMeyerOlkin(pca_data)
print(f"KMO检验值：{kmo.kmo_stat:.4f}")


chi_square_value, p_value = stats.bartlett(*[pca_data[col] for col in pca_data.columns])
print(f"巴特利特球形检验卡方值：{chi_square_value:.4f}, P值：{p_value:.4f}")


pca = PCA(n_components=3, random_state=42)
pca_result = pca.fit_transform(pca_data)

print("主成分方差贡献率：", pca.explained_variance_ratio_.round(4))
print("累计方差贡献率：", sum(pca.explained_variance_ratio_).round(4))

pca_scores = pd.DataFrame(pca_result, columns=['主成分1', '主成分2', '主成分3'])
pca_scores['城市'] = df_scaled['城市']
pca_scores['年份'] = df_scaled['年份']

pca_scores['综合得分'] = (
    pca_scores['主成分1'] * pca.explained_variance_ratio_[0] +
    pca_scores['主成分2'] * pca.explained_variance_ratio_[1] +
    pca_scores['主成分3'] * pca.explained_variance_ratio_[2]
)


fa = FactorAnalysis(n_components=3, random_state=42)
fa_result = fa.fit_transform(pca_data)
fa_scores = pd.DataFrame(fa_result, columns=['因子1', '因子2', '因子3'])

from semopy import Model, fit
cfa_model = """
基础设施支撑 =~ 5G基站密度 + 互联网国际出口带宽 + 数据中心数量
市场发展 =~ 数据交易额 + 数字经济产值 + 跨境电商交易额
创新驱动 =~ 研发经费投入 + 发明专利授权量 + 数字人才数量
"""
model = Model(cfa_model)
fit_result = fit(model, df_scaled)
print("CFA模型拟合结果：\n", fit_result.T)

df_scaled['DEFI'] = pca_scores['综合得分']
print("各城市DEFI排名（2023）：")
print(df_scaled[df_scaled['年份']==2023][['城市', 'DEFI']].sort_values('DEFI', ascending=False).round(4))


cluster_data = df_scaled[df_scaled['年份']==2023][['DEFI', '主成分1', '主成分2', '主成分3']].values


silhouette_scores = []
k_range = range(2, 6)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(cluster_data)
    silhouette_scores.append(silhouette_score(cluster_data, labels))

plt.figure(figsize=(10, 6))
plt.plot(k_range, silhouette_scores, marker='o')
plt.xlabel('聚类数k')
plt.ylabel('轮廓系数')
plt.title('最优聚类数选择')
plt.savefig('最优聚类数.png', dpi=300)
plt.show()

kmeans = KMeans(n_clusters=3, random_state=42)
cluster_labels = kmeans.fit_predict(cluster_data)

city_cluster = pd.DataFrame({
    '城市': df_scaled[df_scaled['年份']==2023]['城市'],
    '聚类标签': cluster_labels,
    'DEFI': df_scaled[df_scaled['年份']==2023]['DEFI']
})

city_cluster['聚类类型'] = city_cluster['聚类标签'].map({
    0: '核心引领型',
    1: '潜力增长型',
    2: '追赶发展型'
})
print("聚类结果：\n", city_cluster)

linkage_matrix = linkage(cluster_data, method='ward')
plt.figure(figsize=(12, 8))
dendrogram(linkage_matrix, labels=df_scaled[df_scaled['年份']==2023]['城市'].values)
plt.title('层次聚类树状图')
plt.savefig('层次聚类图.png', dpi=300)
plt.show()


X = cluster_data
y = cluster_labels

lda = LinearDiscriminantAnalysis()
lda_pred = lda.fit_predict(X, y)

qda = QuadraticDiscriminantAnalysis()
qda_pred = qda.fit_predict(X, y)


print("LDA分类报告：\n", classification_report(y, lda_pred))
print("QDA分类报告：\n", classification_report(y, qda_pred))

print("LDA特征重要性：\n", lda.coef_.round(4))


y = df_2023['DEFI'].values.reshape(-1, 1)

X = df_2023[['人均GDP', '研发经费投入', '5G基站密度']].values

w = libpysal.weights.full(spatial_weights.values)[0]


ols_model = OLS(y, X, name_y='DEFI', name_x=['人均GDP', '研发经费投入', '5G基站密度'])
print("OLS回归结果：\n", ols_model.summary)


slm_model = ML_Lag(y, X, w, name_y='DEFI', name_x=['人均GDP', '研发经费投入', '5G基站密度'])
print("空间滞后模型结果：\n", slm_model.summary)


sem_model = ML_Error(y, X, w, name_y='DEFI', name_x=['人均GDP', '研发经费投入', '5G基站密度'])
print("空间误差模型结果：\n", sem_model.summary)


G = nx.DiGraph()

G.add_nodes_from(od_matrix.index)

for i in od_matrix.index:
    for j in od_matrix.columns:
        if i != j and od_matrix.loc[i, j] > 0:
            G.add_edge(i, j, weight=od_matrix.loc[i, j])


print("网络节点数：", G.number_of_nodes())
print("网络边数：", G.number_of_edges())
print("网络密度：", nx.density(G))

degree_centrality = nx.degree_centrality(G)
betweenness_centrality = nx.betweenness_centrality(G)
closeness_centrality = nx.closeness_centrality(G)

centrality_df = pd.DataFrame({
    '城市': G.nodes,
    '度中心性': [degree_centrality[city] for city in G.nodes],
    '介数中心性': [betweenness_centrality[city] for city in G.nodes],
    '接近中心性': [closeness_centrality[city] for city in G.nodes]
}).sort_values('度中心性', ascending=False)
print("网络中心性分析：\n", centrality_df)


pos = nx.spring_layout(G, seed=42)  
plt.figure(figsize=(14, 10))

node_sizes = [degree_centrality[city] * 5000 for city in G.nodes]
nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='lightblue', alpha=0.8)

edges = G.edges()
weights = [G[u][v]['weight']/1000 for u, v in edges]  # 归一化权重
nx.draw_networkx_edges(G, pos, width=weights, alpha=0.5, edge_color='gray')

nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
plt.title('粤港澳大湾区数据要素流动网络图谱（2023）')
plt.axis('off')
plt.savefig('数据流动网络图谱.png', dpi=300, bbox_inches='tight')
plt.show()


with pd.ExcelWriter('大湾区数据要素流动分析结果.xlsx', engine='openpyxl') as writer:

    df_scaled.to_excel(writer, sheet_name='预处理后数据', index=False)

    pca_scores.to_excel(writer, sheet_name='PCA得分', index=False)

    city_cluster.to_excel(writer, sheet_name='聚类结果', index=False)

    centrality_df.to_excel(writer, sheet_name='网络中心性', index=False)

print("所有分析结果已保存！")