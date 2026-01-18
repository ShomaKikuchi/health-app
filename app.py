import streamlit as st
import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 0. ライブラリ互換性対応
# ==========================================
try:
    from pgmpy.models import DiscreteBayesianNetwork as PgmpyNetwork
except ImportError:
    try:
        from pgmpy.models import BayesianNetwork as PgmpyNetwork
    except ImportError:
        from pgmpy.models import BayesianModel as PgmpyNetwork

from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.inference import VariableElimination

# ページ設定（必ず最初に記述）
st.set_page_config(
    page_title="AI Comprehensive Health Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 1. 拡張AIモデル群
# ==========================================

# --- (A) 高度テキスト分類器 (多クラス分類) ---
class AdvancedSymptomClassifier:
    def __init__(self):
        self.vocab = set()
        self.classes = ['Circulatory', 'Respiratory', 'Digestive', 'Orthopedic', 'Mental', 'Dermatology', 'General', 'Urgent']
        self.word_probs = {c: {} for c in self.classes}
        self.class_probs = {c: 0.0 for c in self.classes}

    def train(self, data):
        total_docs = len(data)
        class_counts = {c: 0 for c in self.classes}
        word_counts = {c: {} for c in self.classes}
        
        for text, label in data:
            if label not in self.classes: continue
            class_counts[label] += 1
            words = text.split()
            for word in words:
                self.vocab.add(word)
                word_counts[label][word] = word_counts[label].get(word, 0) + 1
        
        for c in self.classes:
            # ラプラススムージング
            self.class_probs[c] = (class_counts[c] + 1) / (total_docs + len(self.classes))
            total_words_in_class = sum(word_counts[c].values())
            for word in self.vocab:
                count = word_counts[c].get(word, 0)
                self.word_probs[c][word] = (count + 1) / (total_words_in_class + len(self.vocab))

    def classify(self, text):
        words = text.split()
        scores = {c: math.log(prob) for c, prob in self.class_probs.items()}
        for c in self.classes:
            for word in words:
                if word in self.vocab:
                    scores[c] += math.log(self.word_probs[c][word])
        
        # 確率(softmax的)に変換して返す
        max_score = max(scores.values())
        exp_scores = {k: np.exp(v - max_score) for k, v in scores.items()} # オーバーフロー対策
        total = sum(exp_scores.values())
        normalized = {k: v/total for k, v in exp_scores.items()}
        
        return max(scores, key=scores.get), normalized

@st.cache_resource
def load_classifier():
    clf = AdvancedSymptomClassifier()
    # 大規模学習データ（ハードコード）
    data = [
        # 緊急 (Urgent)
        ("意識 が ない 倒れた", "Urgent"), ("大量 出血 止まらない", "Urgent"), ("激しい 胸痛 冷や汗", "Urgent"), 
        ("呼吸 困難 チアノーゼ", "Urgent"), ("呂律 が 回らない 麻痺", "Urgent"), ("アナフィラキシー ショック", "Urgent"),
        # 循環器 (Circulatory)
        ("胸 が 苦しい 動悸", "Circulatory"), ("不整脈 脈 が 飛ぶ", "Circulatory"), ("血圧 が 高い", "Circulatory"),
        ("足 の むくみ 心不全", "Circulatory"), ("階段 で 息切れ", "Circulatory"),
        # 呼吸器 (Respiratory)
        ("咳 が 止まらない 痰", "Respiratory"), ("喉 が 痛い 風邪", "Respiratory"), ("喘息 ゼーゼー", "Respiratory"),
        ("鼻水 花粉症", "Respiratory"), ("熱 が ある インフルエンザ", "Respiratory"),
        # 消化器 (Digestive)
        ("胃 が 痛い キリキリ", "Digestive"), ("下痢 腹痛", "Digestive"), ("吐き気 嘔吐", "Digestive"),
        ("血便 痔", "Digestive"), ("食欲 が ない", "Digestive"), ("便秘 が 続く", "Digestive"),
        # 整形外科 (Orthopedic)
        ("腰 が 痛い ぎっくり腰", "Orthopedic"), ("骨折 した かも", "Orthopedic"), ("膝 が 痛い", "Orthopedic"),
        ("肩こり 五十肩", "Orthopedic"), ("突き指 捻挫", "Orthopedic"), ("足 が 痺れる", "Orthopedic"),
        # メンタル (Mental)
        ("眠れない 不眠", "Mental"), ("やる気 が 出ない 鬱", "Mental"), ("不安 で 仕方ない", "Mental"),
        ("ストレス が 限界", "Mental"), ("食欲 不振 ストレス", "Mental"), ("パニック", "Mental"),
        # 皮膚科 (Dermatology)
        ("湿疹 痒い", "Dermatology"), ("ニキビ 肌荒れ", "Dermatology"), ("蕁麻疹", "Dermatology"),
        ("火傷 した", "Dermatology"), ("アトピー 乾燥", "Dermatology"),
        # 一般 (General)
        ("健康診断 結果", "General"), ("サプリメント 相談", "General"), ("予防接種", "General"),
        ("ダイエット 食事", "General"), ("筋肉痛", "General"), ("二日酔い", "General")
    ]
    # データを増幅（簡易的な重み付け）
    augmented_data = []
    for d in data:
        for _ in range(5): augmented_data.append(d)
        
    clf.train(augmented_data)
    return clf

# --- (B) 複雑系ベイジアンネットワーク ---
class ComplexRecommender:
    def __init__(self):
        # 構造: 
        # [Age, BMI, Smoke, Exercise] -> [Diabetes, Hypertension] -> [HeartRisk] -> [Insurance, Action]
        self.model = PgmpyNetwork([
            ('Age', 'Diabetes'), ('Age', 'Hypertension'),
            ('BMI', 'Diabetes'), ('BMI', 'Hypertension'),
            ('Smoke', 'Hypertension'), ('Smoke', 'HeartRisk'),
            ('Exercise', 'Diabetes'), ('Exercise', 'HeartRisk'),
            ('Diabetes', 'HeartRisk'), ('Hypertension', 'HeartRisk'),
            ('HeartRisk', 'Insurance'), ('HeartRisk', 'Action')
        ])
        
    def fit_mock_data(self):
        np.random.seed(99)
        n = 5000
        df = pd.DataFrame()
        
        # 1. 基本属性生成
        df['Age'] = np.random.choice([20, 30, 40, 50, 60, 70], size=n)
        df['BMI'] = np.random.choice(['Normal', 'High'], p=[0.7, 0.3], size=n) # High=肥満
        df['Smoke'] = np.random.choice([0, 1], p=[0.7, 0.3], size=n) # 1=喫煙
        df['Exercise'] = np.random.choice([0, 1], p=[0.6, 0.4], size=n) # 1=運動習慣あり
        
        # 2. 中間リスク因子 (確率的依存関係)
        # 糖尿病: 高齢、肥満、運動不足で確率UP
        def get_diabetes(row):
            prob = 0.05
            if row['Age'] >= 50: prob += 0.1
            if row['BMI'] == 'High': prob += 0.2
            if row['Exercise'] == 0: prob += 0.1
            return 1 if np.random.random() < prob else 0
        df['Diabetes'] = df.apply(get_diabetes, axis=1)
        
        # 高血圧: 高齢、肥満、喫煙で確率UP
        def get_ht(row):
            prob = 0.1
            if row['Age'] >= 50: prob += 0.2
            if row['BMI'] == 'High': prob += 0.15
            if row['Smoke'] == 1: prob += 0.15
            return 1 if np.random.random() < prob else 0
        df['Hypertension'] = df.apply(get_ht, axis=1)
        
        # 3. 最終リスク (心疾患リスク)
        def get_heart(row):
            prob = 0.01
            if row['Diabetes'] == 1: prob += 0.2
            if row['Hypertension'] == 1: prob += 0.2
            if row['Smoke'] == 1: prob += 0.1
            return 'High' if np.random.random() < prob else 'Low'
        df['HeartRisk'] = df.apply(get_heart, axis=1)
        
        # 4. 行動変容・保険
        # リスクが高いと高い保険に入りやすい、低いとジムに行くなど
        def get_ins(row):
            if row['HeartRisk'] == 'High': return 'Premium'
            return 'Basic' if np.random.random() < 0.6 else 'None'
        df['Insurance'] = df.apply(get_ins, axis=1)
        
        def get_action(row):
            if row['HeartRisk'] == 'High': return 'Hospital'
            return 'Gym' if row['Exercise'] == 1 else 'Checkup'
        df['Action'] = df.apply(get_action, axis=1)

        # 学習
        self.model.fit(df, estimator=MaximumLikelihoodEstimator)
        self.infer = VariableElimination(self.model)

    def predict(self, age, bmi_high, smoke, exercise):
        # 年齢をカテゴリに丸める
        age_cat = 70
        for a in [20, 30, 40, 50, 60]:
            if age < a + 10: 
                age_cat = a
                break
        
        evidence = {
            'Age': age_cat,
            'BMI': 'High' if bmi_high else 'Normal',
            'Smoke': 1 if smoke else 0,
            'Exercise': 1 if exercise else 0
        }
        
        # 複数のターゲットを推論
        r_heart = self.infer.query(['HeartRisk'], evidence=evidence).values[0] # Highの確率
        r_ins = self.infer.query(['Insurance'], evidence=evidence)
        r_act = self.infer.query(['Action'], evidence=evidence)
        
        # 一番確率の高いラベルを取得するためのヘルパー
        def get_top_label(factor):
            probs = factor.values
            state_names = factor.state_names[factor.variables[0]]
            max_idx = np.argmax(probs)
            return state_names[max_idx], probs[max_idx]

        ins_rec, ins_prob = get_top_label(r_ins)
        act_rec, act_prob = get_top_label(r_act)
        
        return r_heart, ins_rec, act_rec

@st.cache_resource
def load_recommender():
    rec = ComplexRecommender()
    rec.fit_mock_data()
    return rec

# ==========================================
# 2. UI & ロジック
# ==========================================

def main():
    # CSSカスタマイズ
    st.markdown("""
    <style>
    .main-header { font-size: 2.5rem; color: #4F8BF9; font-weight: 800; }
    .sub-header { font-size: 1.5rem; color: #333; font-weight: 600; border-bottom: 2px solid #ddd; padding-bottom: 10px; margin-top: 30px;}
    .card { background-color: #f9f9f9; padding: 20px; border-radius: 10px; box-shadow: 2px 2px 5px rgba(0,0,0,0.1); margin-bottom: 20px; }
    .alert-urgent { background-color: #ffcccc; padding: 15px; border-radius: 5px; border-left: 5px solid #ff0000; color: #990000; font-weight: bold;}
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="main-header">🏥 AI 総合診療プラットフォーム </div>', unsafe_allow_html=True)
    st.markdown("機械学習・ベイズ統計・MCMCを統合し、問診から生涯設計までを一気通貫でサポートします。")

    # --- サイドバー：詳細プロファイル ---
    with st.sidebar:
        st.title("👤 患者プロファイル")
        
        st.subheader("基本属性")
        age = st.number_input("年齢", 20, 90, 45)
        height = st.number_input("身長 (cm)", 140, 200, 170)
        weight = st.number_input("体重 (kg)", 40, 150, 70)
        bmi = weight / ((height/100)**2)
        st.caption(f"BMI: {bmi:.1f} ({'肥満' if bmi>=25 else '標準'})")
        
        st.subheader("生活習慣")
        smoke = st.checkbox("喫煙習慣あり")
        alcohol = st.selectbox("飲酒", ["飲まない", "時々飲む", "毎日飲む"])
        exercise = st.checkbox("定期的な運動習慣あり")
        
        st.subheader("検査データ入力 (異常値検知用)")
        sbp = st.slider("収縮期血圧 (mmHg)", 90, 200, 120)
        bs = st.slider("空腹時血糖 (mg/dL)", 70, 200, 95)
        
        st.markdown("---")
        st.caption("Developed for University Assignment")

    # タブ構成
    tabs = st.tabs(["🩺 総合問診AI", "📊 マルチ疾患リスク", "🧠 ベイズ推論 & 行動", "📈 生涯シミュレーション"])

    # ----------------------------------------------------
    # TAB 1: 総合問診AI (テキスト分類強化版)
    # ----------------------------------------------------
    with tabs[0]:
        st.markdown('<div class="sub-header">Step 1: AI Symptom Checker</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([2, 1])
        with col1:
            user_input = st.text_area("どのような症状がありますか？ (詳細に入力してください)", 
                                      height=150, 
                                      placeholder="例: 昨日から右の横腹が痛くて、吐き気もあります。熱はありません。")
            
            if st.button("AI診断を実行", key="diagnose_btn", type="primary"):
                clf = load_classifier()
                cat, probs = clf.classify(user_input if user_input else " ")
                
                # 結果表示
                st.markdown("### 🔍 AI診断結果")
                
                # 緊急度判定
                if cat == "Urgent":
                    st.markdown('<div class="alert-urgent">🚨 判定: 緊急 (URGENT)<br>直ちに救急車を呼ぶか、救急外来を受診してください。</div>', unsafe_allow_html=True)
                
                # カテゴリ表示
                cat_map = {
                    "Circulatory": "循環器内科 (心臓・血管)",
                    "Respiratory": "呼吸器内科 (肺・気管)",
                    "Digestive": "消化器内科 (胃腸)",
                    "Orthopedic": "整形外科 (骨・筋肉)",
                    "Mental": "心療内科・精神科",
                    "Dermatology": "皮膚科",
                    "General": "一般内科",
                    "Urgent": "救急科"
                }
                st.success(f"推奨受診科: **{cat_map.get(cat, cat)}**")
                
                # 確率の内訳グラフ
                chart_data = pd.DataFrame({
                    "Category": list(probs.keys()),
                    "Probability": list(probs.values())
                }).sort_values("Probability", ascending=True)
                
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.barh(chart_data["Category"], chart_data["Probability"], color="#4F8BF9")
                ax.set_xlabel("Confidence Score")
                st.pyplot(fig)
                
        with col2:
            st.info("💡 **ヒント**\n\nこのAIは自然言語処理(NLP)を用いて、入力された文章の特徴語から統計的に診療科を推測しています。\n\n「胸が痛い」なら循環器、「眠れない」ならメンタルといった具合です。")

    # ----------------------------------------------------
    # TAB 2: マルチ疾患リスク (ベイズ推定)
    # ----------------------------------------------------
    with tabs[1]:
        st.markdown('<div class="sub-header">Step 2: Bayesian Risk Analysis</div>', unsafe_allow_html=True)
        st.write("入力された検査値と、一般的な有病率に基づいて、各疾患の**「真の罹患確率（適合率）」**を一括計算します。")

        # 疾患データベース (感度/特異度/有病率/基準値)
        diseases = {
            "高血圧症": {"sens": 0.95, "spec": 0.90, "prev": 0.40 if age > 50 else 0.10, "is_pos": sbp >= 140},
            "糖尿病":   {"sens": 0.90, "spec": 0.95, "prev": 0.15 if bmi >= 25 else 0.05, "is_pos": bs >= 126},
            "がん検診(仮)": {"sens": 0.85, "spec": 0.90, "prev": 0.01 + (age/1000), "is_pos": st.checkbox("がん検診で要精査と言われた")},
            "心疾患リスク": {"sens": 0.80, "spec": 0.85, "prev": 0.05 if smoke else 0.02, "is_pos": cat == "Circulatory" if 'cat' in locals() else False}
        }

        cols = st.columns(len(diseases))
        results = {}

        for i, (name, params) in enumerate(diseases.items()):
            with cols[i]:
                st.markdown(f"#### {name}")
                
                # 検査結果の表示
                result_str = "陽性(+)" if params["is_pos"] else "陰性(-)"
                st.write(f"判定: **{result_str}**")
                
                # ベイズ計算
                if params["is_pos"]:
                    fpr = 1 - params["spec"]
                    ppv = (params["sens"] * params["prev"]) / (params["sens"] * params["prev"] + fpr * (1 - params["prev"]))
                    risk_val = ppv
                    st.metric("真のリスク", f"{ppv*100:.1f}%", delta="要注意" if ppv > 0.3 else None)
                else:
                    risk_val = params["prev"] * 0.1 # 陰性でもゼロではない
                    st.metric("残存リスク", f"{risk_val*100:.1f}%", delta_color="normal")
                
                results[name] = risk_val
                st.caption(f"事前確率: {params['prev']*100:.1f}%")

        # リスク総括
        max_risk_disease = max(results, key=results.get)
        if results[max_risk_disease] > 0.2:
            st.warning(f"⚠️ 全体分析: **{max_risk_disease}** のリスクが最も高く出ています。重点的な対策が必要です。")

    # ----------------------------------------------------
    # TAB 3: ベイジアンネットワーク推論
    # ----------------------------------------------------
    with tabs[2]:
        st.markdown('<div class="sub-header">Step 3: Causal Inference & Recommendation</div>', unsafe_allow_html=True)
        
        col_bn_L, col_bn_R = st.columns([1, 1])
        
        rec_engine = load_recommender()
        heart_risk_prob, rec_ins, rec_act = rec_engine.predict(age, bmi >= 25, smoke, exercise)
        
        with col_bn_L:
            st.markdown("### 🕸 因果推論モデル")
            st.write("あなたの属性(年齢, BMI, 習慣)をベイジアンネットワークに入力し、潜在的なリスクと推奨行動を導き出しました。")
            
            st.markdown(f"""
            - **心疾患ハイリスク確率**: `{heart_risk_prob*100:.1f}%`
            - **推奨保険プラン**: `{rec_ins}`
            - **推奨アクション**: `{rec_act}`
            """)
            
            # グラフ化
            st.bar_chart({"Low Risk": 1-heart_risk_prob, "High Risk": heart_risk_prob})

        with col_bn_R:
            st.markdown("### 💡 AIアドバイザー")
            if rec_act == "Hospital":
                st.error("【重要】医療機関への相談を強く推奨します。リスク因子が複合しています。")
            elif rec_act == "Gym":
                st.success("【提案】運動習慣が良い影響を与えています。ジムやスポーツで維持しましょう。")
            else:
                st.info("【提案】定期健診(Checkup)を継続してください。現状の維持が目標です。")
                
            if rec_ins == "Premium":
                st.write("保険: **手厚い保障**が必要です。生活習慣病特約などを検討してください。")
            else:
                st.write("保険: **基本的な保障**で十分そうです。")

    # ----------------------------------------------------
    # TAB 4: 生涯シミュレーション (MCMC)
    # ----------------------------------------------------
    with tabs[3]:
        st.markdown('<div class="sub-header">Step 4: Lifetime Health Simulation</div>', unsafe_allow_html=True)
        st.write("モンテカルロ法を用いて、現在から**80歳までの健康状態と医療費**を1000通りのパラレルワールドでシミュレーションします。")
        
        if st.button("🚀 生涯シミュレーション開始"):
            sim_years = 81 - int(age)
            if sim_years <= 0:
                st.error("年齢設定が高すぎます。")
            else:
                sim_data = []
                # ベースリスク
                base_risk = results.get("心疾患リスク", 0.05) + results.get("糖尿病", 0.05)
                
                progress_bar = st.progress(0)
                
                # MCMC (1000 chains)
                n_chains = 1000
                total_costs_final = []
                
                # 高速化のためNumpyでベクトル処理
                # (年齢ごとのリスク上昇係数: 毎年1.05倍になると仮定)
                risk_factors = base_risk * (1.05 ** np.arange(sim_years))
                # 確率が1を超えないようにクリップ
                risk_factors = np.clip(risk_factors, 0, 0.9)
                
                all_costs = np.zeros((n_chains, sim_years))
                
                for y in range(sim_years):
                    current_age = int(age) + y
                    p = risk_factors[y]
                    
                    # ベルヌーイ試行 (全チェーン一括)
                    sick_events = np.random.random(n_chains) < p
                    
                    # コスト計算
                    # 病気: 正規分布 N(100, 50), 健康: 一様分布 U(0, 5)
                    sick_costs = np.random.normal(100, 50, n_chains)
                    healthy_costs = np.random.uniform(0, 5, n_chains)
                    
                    costs = np.where(sick_events, sick_costs, healthy_costs)
                    costs = np.maximum(costs, 0) # 負の値は0
                    
                    all_costs[:, y] = costs
                    
                    if y % 5 == 0:
                        progress_bar.progress((y + 1) / sim_years)
                
                progress_bar.empty()
                
                # 累積コスト
                cumulative_costs = np.cumsum(all_costs, axis=1)
                avg_trajectory = np.mean(cumulative_costs, axis=0)
                p95_trajectory = np.percentile(cumulative_costs, 95, axis=0)
                p5_trajectory = np.percentile(cumulative_costs, 5, axis=0)
                
                # プロット
                fig, ax = plt.subplots(figsize=(10, 5))
                ages = np.arange(int(age), 81)
                
                ax.plot(ages, avg_trajectory, label="平均予測 (Average)", color="blue", linewidth=2)
                ax.fill_between(ages, p5_trajectory, p95_trajectory, color="blue", alpha=0.1, label="90%予測区間")
                
                ax.set_title(f"{age}歳から80歳までの累積医療費予測")
                ax.set_xlabel("年齢")
                ax.set_ylabel("累積医療費 (万円)")
                ax.legend()
                ax.grid(True, linestyle='--', alpha=0.6)
                st.pyplot(fig)
                
                # 結論
                final_avg = avg_trajectory[-1]
                st.write(f"### 🔮 シミュレーション結果")
                st.write(f"80歳時点での予想累積医療費（平均）: **{final_avg:,.0f} 万円**")
                st.write(f"最悪のシナリオ（上位5%のリスク）: **{p95_trajectory[-1]:,.0f} 万円**")
                
                if final_avg > 1000:
                    st.warning("将来的な医療費負担が大きくなる可能性があります。早めの資産形成と健康管理を推奨します。")
                else:
                    st.success("平均的な医療費の範囲内に収まる予測です。")

if __name__ == "__main__":
    main()