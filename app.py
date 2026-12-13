import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import streamlit as st

plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
plt.rcParams['axes.unicode_minus'] = False

# -------------------- 页面基础配置 --------------------
st.set_page_config(
    page_title="事故严重程度预测系统",
    page_icon="🚗",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 兼容：优先 charts，不存在就用中文“图表”
if os.path.exists(os.path.join(BASE_DIR, "charts")):
    CHART_DIR = os.path.join(BASE_DIR, "charts")
else:
    CHART_DIR = os.path.join(BASE_DIR, "图表")

st.markdown("""
<style>
.hero-wrap{
    background: linear-gradient(135deg, #1f6feb 0%, #20c9c0 100%);
    padding:40px 20px;
    border-radius:20px;
    color:white;
    text-align:center;
    margin-bottom:20px;
}
.card-white{
    background:#ffffffdd;
    color:#222;
    padding:20px;
    border-radius:16px;
}
.banner {
    padding: 26px 30px; border-radius: 16px;
    background: linear-gradient(120deg, #1f6feb 0%, #4a90e2 55%, #ff7a45 100%);
    color: white; margin-bottom: 18px;
}
.card {
    background: #f6f8fc; border-radius: 14px; padding: 18px 20px;
    border-left: 5px solid #1f6feb; margin-bottom: 14px;
}
</style>
""", unsafe_allow_html=True)

# -------------------- 加载训练产物 --------------------
@st.cache_resource
def load_artifacts():
    try:
        preprocessor = joblib.load(os.path.join(BASE_DIR, "preprocessor.pkl"))
        top_idx      = joblib.load(os.path.join(BASE_DIR, "top_idx.pkl"))
        model        = joblib.load(os.path.join(BASE_DIR, "xgb_model.pkl"))
        return preprocessor, top_idx, model
    except Exception as e:
        st.error(f"模型文件加载失败：{e}")
        return None, None, None

preprocessor, top_idx, best_model = load_artifacts()

# -------------------- 工具函数 --------------------
def show_image(filename, caption):
    path = os.path.join(CHART_DIR, filename)
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.info(f"🖼️ 待放入图表：`{os.path.basename(CHART_DIR)}/{filename}`（{caption}）")

def to_int(opt):
    return 1 if opt == "是" else 0

# -------------------- 模型对比指标 --------------------
MODEL_RESULTS = {
    "Logistic Regression": {"Acc": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "AUC": 0.0},
    "Decision Tree":       {"Acc": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "AUC": 0.0},
    "Random Forest":       {"Acc": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "AUC": 0.0},
    "AdaBoost":            {"Acc": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "AUC": 0.0},
    "GBDT":                {"Acc": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "AUC": 0.0},
    "Extra Trees":         {"Acc": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "AUC": 0.0},
    "SGD":                 {"Acc": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "AUC": 0.0},
    "Bagging":             {"Acc": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "AUC": 0.0},
    "KNN":                 {"Acc": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "AUC": 0.0},
    "XGBoost":             {"Acc": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "AUC": 0.0},
}

# -------------------- 侧边栏导航（selectbox，稳定） --------------------
st.sidebar.markdown("## 功能导航")
st.sidebar.caption("选择板块切换")

page_list = [
    "🏠 项目概览与数据来源",
    "📈 数据探索与图表",
    "🧠 方法思路与模型对比",
    "🔮 在线预测",
]
page = st.sidebar.selectbox("跳转页面", page_list)

# ============================================================
# 页面一：项目概览与数据来源
# ============================================================
if page == "🏠 项目概览与数据来源":
    st.markdown("""
    <div class="hero-wrap">
        <h1>US-Accidents 交通事故严重程度预测</h1>
        <h3>基于气象、道路与时空特征的事故严重程度分类</h3>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="card-white">
            <h4>🎯 研究目标</h4>
            <p>利用美国交通事故数据集，结合气象、道路、时空特征，完成交通事故严重程度二分类任务，区分普通事故与严重事故。</p>
            <h4>📁 数据来源</h4>
            <p>US-Accidents 公开数据集，Kaggle 提供，包含道路、天气、时间等事故记录。</p>
            <h4>🧩 建模任务</h4>
            <p>二分类任务：普通事故 / 严重事故；对比十种传统机器学习模型效果。</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="card-white">
            <h4>📊 数据状态</h4>
            <p>原始记录：约 700 万条<br>抽样后有效样本：40 万条<br>任务：二分类（普通 / 严重）</p>
        </div>
        """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div class="card-white"><h5>⏱️ 时间与地点特征</h5><p>事故发生时刻、星期、季节、地理位置等时空信息。</p></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="card-white"><h5>🌧️ 道路与天气特征</h5><p>道路属性、能见度、降水、温度等环境气象指标。</p></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="card-white"><h5>🚗 车辆与环境特征</h5><p>道路标识、路口、信号灯、斑马线等交通设施特征。</p></div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 补充说明")
    st.info("数据集存在类别不平衡，Severity ≥3 标记为严重事故（类别 1），其余为普通事故（类别 0）。")

# ============================================================
# 页面二：数据探索与图表
# ============================================================
elif page == "📈 数据探索与图表":
    st.title("📈 数据探索与可视化")
    st.write("以下图表来自 Notebook 实际运行结果。")

    left, right = st.columns(2)
    with left:
        show_image("label_distribution.png", "事故严重程度标签分布")
        show_image("correlation_heatmap.png", "数值特征皮尔逊相关热力图")
    with right:
        show_image("hour_month_dist.png", "小时 / 月份分布")
        show_image("category_count.png", "天气 / 昼夜等类别特征计数")

    st.markdown("### 图表命名对照")
    table = pd.DataFrame(
        [
            ["label_distribution.png", "标签分布（普通 / 严重事故数量）"],
            ["correlation_heatmap.png", "数值特征相关热力图"],
            ["hour_month_dist.png", "事故发生小时、月份分布"],
            ["category_count.png", "天气 / 昼夜等类别特征计数"],
            ["feature_importance.png", "特征重要性排序"],
            ["roc_curve.png", "各模型 ROC 曲线"],
            ["confusion_matrix.png", "最优模型混淆矩阵"],
            ["model_metric_bar.png", "10 个分类模型指标对比（召回率 / F1 / AUC）"],
        ],
        columns=["文件名", "对应内容"],
    )
    st.dataframe(table, use_container_width=True, hide_index=True)

# ============================================================
# 页面三：方法思路与模型对比
# ============================================================
elif page == "🧠 方法思路与模型对比":
    st.title("🧠 建模方法与思路")
    st.write("项目按「探查 → 清洗 → 特征工程 → 特征筛选 → 多模型对比 → 评估解释」流程展开。")

    steps = [
        ("1. 数据读取与探查", "读取本地 CSV，做描述统计，绘制直方图、KDE 核密度图，结合缺失值热力图、相关热力图了解数据质量与变量关系。"),
        ("2. 数据清洗", "去重；采用 IQR 四分位距法剔除数值异常值；连续特征中位数填充，降雨量缺失填 0，类别特征众数填充。"),
        ("3. 特征工程", "从 Start_Time 拆分小时、月份、是否周末；布尔特征转 0/1；分类特征独热编码，连续特征标准化。"),
        ("4. 特征筛选", "以随机森林重要性为依据，按累计重要性阈值筛选关键特征，去除冗余，最终保留 23 个特征送入模型。"),
        ("5. 多模型对比", "GridSearchCV + 5 折分层交叉验证，对比逻辑回归、决策树、随机森林、AdaBoost、GBDT、极端随机树、SGD、Bagging、KNN、XGBoost。"),
        ("6. 不平衡处理", "采用 class_weight 类别加权缓解不平衡，对比不同策略下少数类召回率与 F1 变化。"),
        ("7. 评估与解释", "用 Accuracy / Precision / Recall / F1 / AUC / 混淆矩阵 / ROC 评估，并结合特征重要性分析关键影响因素。"),
    ]
    for t, d in steps:
        with st.expander(t, expanded=True):
            st.write(d)

    st.markdown("### 模型对比结果")
    res_df = pd.DataFrame(MODEL_RESULTS).T
    res_df.index.name = "模型"
    st.dataframe(res_df.round(3), use_container_width=True)

    if (res_df["AUC"] > 0).any():
        fig, ax = plt.subplots(figsize=(10, 4.5))
        x = np.arange(len(res_df))
        ax.bar(x - 0.2, res_df["AUC"], width=0.4, label="AUC", color="#1f6feb")
        ax.bar(x + 0.2, res_df["F1"], width=0.4, label="F1", color="#ff7a45")
        ax.set_xticks(x)
        ax.set_xticklabels(res_df.index, rotation=35, ha="right")
        ax.set_ylim(0, 1)
        ax.legend()
        ax.set_title("Model AUC & F1 Comparison")
        st.pyplot(fig)
    else:
        st.info("把 Notebook 跑出的各模型指标填入代码顶部 `MODEL_RESULTS`，这里会自动生成对比柱状图。")

    left, right = st.columns(2)
    with left:
        show_image("feature_importance.png", "特征重要性排序")
    with right:
        show_image("roc_curve.png", "ROC 曲线对比")
    show_image("confusion_matrix.png", "最优模型混淆矩阵")

# ============================================================
# 页面四：在线预测
# ============================================================
else:
    st.title("🔮 事故严重程度在线预测")
    st.write("填写事故发生时的气象、时间与道路条件，系统预测事故属于普通事故还是严重事故。")

    if best_model is None or preprocessor is None or top_idx is None:
        st.error("模型或预处理文件未加载成功，无法进行预测！")
    else:
        with st.form("predict_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                temperature = st.number_input("温度 (F)", value=60.0)
                humidity    = st.number_input("湿度 (%)", value=45.0)
                visibility  = st.number_input("能见度 (mi)", value=10.0)
                wind_speed  = st.number_input("风速 (mph)", value=4.0)
                precipitation = st.number_input("降雨量 (in)", value=0.0)
            with col2:
                hour   = st.slider("发生小时 (0-23)", 0, 23, 11)
                month  = st.slider("月份 (1-12)", 1, 12, 5)
                weather = st.selectbox(
                    "天气状况",
                    ["Clear", "Cloudy", "Overcast", "Rain", "Light Rain",
                     "Heavy Rain", "Snow", "Fog", "Windy"],
                )
                daylight = st.selectbox("白天 / 夜间", ["Day", "Night"])
            with col3:
                is_weekend     = st.radio("是否周末", ["否", "是"], index=0)
                junction       = st.radio("是否路口", ["否", "是"], index=0)
                traffic_signal = st.radio("有无信号灯", ["否", "是"], index=0)
                crossing       = st.radio("有无斑马线", ["否", "是"], index=0)
            submitted = st.form_submit_button("🚀 开始预测")

        if submitted:
            input_data = pd.DataFrame(
                [[temperature, humidity, visibility, wind_speed, precipitation,
                  hour, month, weather, daylight,
                  to_int(is_weekend), to_int(junction),
                  to_int(traffic_signal), to_int(crossing)]],
                columns=[
                    'Temperature(F)', 'Humidity(%)', 'Visibility(mi)',
                    'Wind_Speed(mph)', 'Precipitation(in)',
                    'hour', 'month', 'Weather_Condition', 'Sunrise_Sunset',
                    'is_weekend', 'Junction', 'Traffic_Signal', 'Crossing'
                ],
            )
            try:
                input_113 = preprocessor.transform(input_data)
                input_23  = input_113[:, top_idx]
                prob = best_model.predict_proba(input_23)[0][1]
                pred_class = 1 if prob >= 0.5 else 0

                st.markdown("---")
                r1, r2 = st.columns(2)
                r1.metric("严重事故预测概率", f"{prob:.3f}")
                if pred_class == 1:
                    r2.error("🟠 预测结果：严重事故（对交通影响大，需重点处置）")
                    st.progress(float(prob))
                else:
                    r2.success("🔵 预测结果：普通事故（对交通影响较小）")
                    st.progress(1 - float(prob))

                with st.expander("查看本次输入特征"):
                    st.dataframe(input_data.T.rename(columns={0: "取值"}))
            except Exception as e:
                st.error(f"预测过程出错：{e}")
