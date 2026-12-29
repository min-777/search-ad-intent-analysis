"""
Round 1 搜索广告高意向流量识别与预算分配项目
====================================================

本脚本是可复现的商业分析流水线，包含：
1. 读取并解析广告点击数据；
2. 构造当前样本特征和历史行为特征；
3. 做 22、23、24 日三个时间窗口验证；
4. 做时间外概率校准；
5. 在 24 日验证集上比较随机定向与模型定向的预算收益；
6. 给 25 日 Test B 生成高意向评分名单；
7. 建立 SQLite 指标库并保存 SQL 分析结果；
8. 生成 SHAP 可解释性摘要和 Streamlit 看板数据。
"""

from pathlib import Path
import os
import sqlite3
import json
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

from lightgbm import LGBMClassifier
from sklearn.metrics import (
    log_loss,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("AD_DATA_DIR", ROOT / "data"))
PROJECT = ROOT / "business_project"
OUTPUT = ROOT / "outputs" / "business_project"
OUTPUT.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA / "round1_ijcai_18_train_20180301.txt"
TEST_B_PATH = DATA / "round1_ijcai_18_test_b_20180418.txt"
DB_PATH = OUTPUT / "ad_project.db"

RANDOM_STATE = 42
ALPHA = 20
ID_COLS = ["user_id", "item_id", "shop_id", "item_brand_id", "item_city_id"]

NUMERIC_MISSING_COLS = [
    "item_id", "item_brand_id", "item_city_id",
    "item_price_level", "item_sales_level",
    "item_collected_level", "item_pv_level",
    "user_id", "user_gender_id", "user_age_level",
    "user_occupation_id", "user_star_level",
    "context_page_id", "shop_id", "shop_review_num_level",
    "shop_review_positive_rate", "shop_star_level",
    "shop_score_service", "shop_score_delivery",
    "shop_score_description",
]

BASE_FEATURES = [
    "item_price_level", "item_sales_level",
    "item_collected_level", "item_pv_level",
    "user_gender_id", "user_age_level",
    "user_occupation_id", "user_star_level",
    "context_page_id", "shop_review_num_level",
    "shop_review_positive_rate", "shop_star_level",
    "shop_score_service", "shop_score_delivery",
    "shop_score_description", "hour", "minute",
    "property_num", "pred_cate_num", "pred_prop_num",
]
HISTORY_FEATURES = [col + suffix for col in ID_COLS for suffix in ["_cnt", "_cvr"]]
FEATURES = BASE_FEATURES + HISTORY_FEATURES


def count_valid_properties(text):
    """统计商品属性列表中有效属性的数量，过滤空值和 -1。"""
    values = str(text).split(";")
    return sum(value not in ("", "-1") for value in values)


def count_query_categories(text):
    """统计 Query 预测类目数量。"""
    values = str(text).split(";")
    return sum(value not in ("", "-1") for value in values)


def count_query_properties(text):
    """统计 Query 每个类目下的有效属性总数。"""
    total = 0
    for part in str(text).split(";"):
        if ":" in part:
            properties = part.split(":", 1)[1].split(",")
            total += sum(value not in ("", "-1") for value in properties)
    return total


def add_base_features(data):
    """基于当前行构造基础特征，并保留建模所需的时间字段。"""
    data = data.copy()

    data["datetime"] = (
        pd.to_datetime(data["context_timestamp"], unit="s", utc=True)
        .dt.tz_convert("Asia/Shanghai")
    )
    data["day"] = data["datetime"].dt.day
    data["hour"] = data["datetime"].dt.hour
    data["minute"] = data["datetime"].dt.minute

    data["property_num"] = data["item_property_list"].map(count_valid_properties)
    data["pred_cate_num"] = data["predict_category_property"].map(count_query_categories)
    data["pred_prop_num"] = data["predict_category_property"].map(count_query_properties)

    for col in NUMERIC_MISSING_COLS:
        if col in data.columns:
            data[col] = data[col].mask(data[col] == -1)

    return data


def add_history_features(target_df, history_df):
    """当前样本只使用更早日期的历史次数和历史平滑转化率。"""
    result = target_df.copy()

    if len(history_df) == 0:
        result["_prior"] = np.nan
        prior = 0.02
    else:
        prior = history_df["is_trade"].mean()

    result["history_prior"] = prior

    for col in ID_COLS:
        counts = history_df.groupby(col).size()
        result[col + "_cnt"] = result[col].map(counts).fillna(0)

        stats = history_df.groupby(col)["is_trade"].agg(["sum", "count"])
        smoothed_cvr = (stats["sum"] + ALPHA * prior) / (stats["count"] + ALPHA)
        result[col + "_cvr"] = result[col].map(smoothed_cvr).fillna(prior)

    return result


def build_walk_forward_data(raw):
    """为 19–24 日逐日构造特征，每天只使用当天之前的数据。"""
    parts = []
    for current_day in range(19, 25):
        current = raw[raw["day"] == current_day].copy()
        history = raw[raw["day"] < current_day].copy()
        parts.append(add_history_features(current, history))

    walk = pd.concat(parts, ignore_index=True)
    return walk


def build_model():
    """统一的 LightGBM 基线配置。"""
    return LGBMClassifier(
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_jobs=4,
        random_state=RANDOM_STATE,
        verbose=-1,
    )


def topk_metrics(y_true, score, fractions=(0.05, 0.10, 0.20, 0.30)):
    """计算 Top-K 成交率、Lift 和正样本覆盖率。"""
    frame = pd.DataFrame({"y": np.asarray(y_true), "score": np.asarray(score)})
    frame = frame.sort_values("score", ascending=False).reset_index(drop=True)

    base_rate = frame["y"].mean()
    total_positive = frame["y"].sum()
    rows = []

    for fraction in fractions:
        n = max(1, int(len(frame) * fraction))
        top = frame.head(n)
        top_rate = top["y"].mean()
        rows.append({
            "top_percent": int(round(fraction * 100)),
            "n": n,
            "conversion_rate": top_rate,
            "lift": top_rate / base_rate if base_rate else np.nan,
            "positive_capture": top["y"].sum() / total_positive if total_positive else np.nan,
        })

    return pd.DataFrame(rows)


def evaluate_score(y_true, score, prefix=""):
    """统一计算概率、排序和业务指标。"""
    metrics = {
        prefix + "LogLoss": log_loss(y_true, score),
        prefix + "ROC_AUC": roc_auc_score(y_true, score),
        prefix + "PR_AUC": average_precision_score(y_true, score),
        prefix + "Brier": brier_score_loss(y_true, score),
        "positive_rate": float(np.mean(y_true)),
        "mean_prediction": float(np.mean(score)),
    }
    return metrics


def save_plot_calibration(y_true, raw_score, calibrated_score):
    """保存原始分数与校准分数的校准曲线。"""
    plt.figure(figsize=(6, 5))

    for score, label in [(raw_score, "原始分数"), (calibrated_score, "校准分数")]:
        frac_pos, mean_pred = calibration_curve(
            y_true, score, n_bins=10, strategy="quantile"
        )
        plt.plot(mean_pred, frac_pos, marker="o", label=label)

    plt.plot([0, 1], [0, 1], linestyle="--", label="完美校准")
    plt.xlabel("预测成交率")
    plt.ylabel("真实成交率")
    plt.title("概率校准曲线：24 日时间外验证")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT / "calibration_curve.png", dpi=160)
    plt.close()


def save_plot_score_deciles(valid):
    """分数十分位与真实成交率。"""
    data = valid.copy()
    data["score_decile"] = pd.qcut(
        data["calibrated_cvr"].rank(method="first"),
        q=10,
        labels=False,
    ) + 1

    deciles = data.groupby("score_decile").agg(
        samples=("is_trade", "size"),
        conversion_rate=("is_trade", "mean"),
        avg_score=("calibrated_cvr", "mean"),
    ).reset_index()

    plt.figure(figsize=(8, 4))
    plt.bar(deciles["score_decile"].astype(str), deciles["conversion_rate"])
    plt.xlabel("模型分数十分位（1=最低，10=最高）")
    plt.ylabel("真实成交率")
    plt.title("分数十分位与真实成交率")
    plt.tight_layout()
    plt.savefig(OUTPUT / "score_deciles.png", dpi=160)
    plt.close()

    return deciles


def save_plot_time_windows(time_metrics):
    """保存多时间窗口指标图。"""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(time_metrics["validation_day"], time_metrics["ROC_AUC"], marker="o", label="ROC-AUC")
    ax.plot(time_metrics["validation_day"], time_metrics["PR_AUC"], marker="o", label="PR-AUC")
    ax.plot(time_metrics["validation_day"], time_metrics["Top10_Lift"] / 10, marker="o", label="Top10 Lift / 10")
    ax.set_xlabel("验证日期（9 月）")
    ax.set_ylabel("指标值")
    ax.set_title("多时间窗口验证稳定性")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT / "time_window_stability.png", dpi=160)
    plt.close()


def simulate_policy(valid, score_col, n_targets, cost_per_target, gross_margin, relative_uplift):
    """按固定预算模拟随机定向和模型定向的预期收益。"""
    data = valid.copy().reset_index(drop=True)

    random_state = np.random.default_rng(RANDOM_STATE)
    random_idx = random_state.choice(len(data), size=min(n_targets, len(data)), replace=False)
    model_idx = data.nlargest(min(n_targets, len(data)), score_col).index

    rows = []
    for policy, indices in [("随机定向", random_idx), ("模型定向", model_idx)]:
        selected = data.loc[indices]
        baseline_conversions = selected[score_col].sum()
        incremental_conversions = baseline_conversions * relative_uplift
        incremental_margin = incremental_conversions * gross_margin
        cost = len(selected) * cost_per_target
        net_value = incremental_margin - cost
        rows.append({
            "policy": policy,
            "targets": len(selected),
            "avg_cvr": selected[score_col].mean(),
            "expected_baseline_conversions": baseline_conversions,
            "expected_incremental_conversions": incremental_conversions,
            "incremental_margin": incremental_margin,
            "cost": cost,
            "net_value": net_value,
            "roi": net_value / cost if cost else np.nan,
        })

    return pd.DataFrame(rows)


def budget_sensitivity(valid, n_targets, cost_per_target, gross_margin, relative_uplifts):
    """对触达成本和增量提升做敏感性分析。"""
    rows = []
    for uplift in relative_uplifts:
        table = simulate_policy(
            valid=valid,
            score_col="calibrated_cvr",
            n_targets=n_targets,
            cost_per_target=cost_per_target,
            gross_margin=gross_margin,
            relative_uplift=uplift,
        )
        for _, row in table.iterrows():
            rows.append({
                "relative_uplift": uplift,
                **row.to_dict(),
            })
    return pd.DataFrame(rows)


def build_sql_layer(daily, time_metrics, deciles, topk, policy, sensitivity):
    """将核心分析结果写入 SQLite，并执行 SQL 生成可复用指标表。"""
    if DB_PATH.exists():
        DB_PATH.unlink()

    with sqlite3.connect(DB_PATH) as conn:
        daily.to_sql("daily_metrics", conn, index=False, if_exists="replace")
        time_metrics.to_sql("time_window_metrics", conn, index=False, if_exists="replace")
        deciles.to_sql("score_deciles", conn, index=False, if_exists="replace")
        topk.to_sql("topk_metrics", conn, index=False, if_exists="replace")
        policy.to_sql("budget_policy", conn, index=False, if_exists="replace")
        sensitivity.to_sql("budget_sensitivity", conn, index=False, if_exists="replace")

    sql = """
-- 每日成交趋势
SELECT day, samples, conversions, conversion_rate
FROM daily_metrics
ORDER BY day;

-- 不同模型分数十分位的真实成交率
SELECT score_decile, samples, avg_score, conversion_rate
FROM score_deciles
ORDER BY score_decile;

-- 多时间窗口稳定性
SELECT validation_day, ROC_AUC, PR_AUC, Top10_Lift, Top10_Capture
FROM time_window_metrics
ORDER BY validation_day;

-- 随机定向与模型定向的预算收益
SELECT policy, targets, avg_cvr, expected_incremental_conversions,
       incremental_margin, cost, net_value, roi
FROM budget_policy
ORDER BY policy;
"""
    (PROJECT / "metrics.sql").write_text(sql, encoding="utf-8")
    return DB_PATH


def create_shap_outputs(model, valid, sample_size=500):
    """用 SHAP 解释模型，保存摘要图和平均绝对 SHAP 值。"""
    import shap

    sample = valid[FEATURES].sample(
        n=min(sample_size, len(valid)),
        random_state=RANDOM_STATE,
    )

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    if isinstance(shap_values, list):
        values = shap_values[1]
    else:
        values = shap_values

    plt.figure()
    shap.summary_plot(values, sample, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(OUTPUT / "shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(values).mean(axis=0)
    shap_table = pd.DataFrame({
        "feature": FEATURES,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False)
    shap_table.to_csv(OUTPUT / "shap_importance.csv", index=False, encoding="utf-8-sig")
    return shap_table


def main():
    print("1/9 读取训练数据并构造基础特征...")
    raw = pd.read_csv(TRAIN_PATH, sep=" ")
    raw = add_base_features(raw)

    daily = raw.groupby("day").agg(
        samples=("is_trade", "size"),
        conversions=("is_trade", "sum"),
        conversion_rate=("is_trade", "mean"),
    ).reset_index()
    daily.to_csv(OUTPUT / "daily_metrics.csv", index=False, encoding="utf-8-sig")

    print("2/9 构造逐日历史特征...")
    walk = build_walk_forward_data(raw)
    walk.to_pickle(OUTPUT / "walk_forward_data.pkl")

    print("3/9 进行 22、23、24 日多时间窗口验证...")
    window_rows = []
    predictions = {}

    for cutoff in [22, 23, 24]:
        train = walk[walk["day"] < cutoff]
        valid_day = walk[walk["day"] == cutoff]
        model = build_model()
        model.fit(train[FEATURES], train["is_trade"])
        score = model.predict_proba(valid_day[FEATURES])[:, 1]
        predictions[cutoff] = score

        row = {
            "validation_day": cutoff,
            "train_rows": len(train),
            "valid_rows": len(valid_day),
            **evaluate_score(valid_day["is_trade"], score),
        }
        tk = topk_metrics(valid_day["is_trade"], score)
        top10 = tk[tk["top_percent"] == 10].iloc[0]
        row["Top10_Lift"] = top10["lift"]
        row["Top10_Capture"] = top10["positive_capture"]
        window_rows.append(row)

    time_metrics = pd.DataFrame(window_rows)
    time_metrics.to_csv(OUTPUT / "time_window_metrics.csv", index=False, encoding="utf-8-sig")
    save_plot_time_windows(time_metrics)

    print("4/9 使用 22、23 日时间外预测做等渗概率校准...")
    calib_frames = []
    for day in [22, 23]:
        part = walk[walk["day"] == day][["instance_id", "is_trade"]].copy()
        part["raw_score"] = predictions[day]
        calib_frames.append(part)

    calib_data = pd.concat(calib_frames, ignore_index=True)
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(calib_data["raw_score"], calib_data["is_trade"])

    valid = walk[walk["day"] == 24].copy()
    valid["raw_score"] = predictions[24]
    valid["calibrated_cvr"] = calibrator.predict(valid["raw_score"])

    # 保存验证集逐样本分数，供看板做交互式预算模拟。
    valid[[
        "instance_id", "day", "is_trade", "raw_score", "calibrated_cvr"
    ]].to_csv(
        OUTPUT / "validation_scores_day24.csv",
        index=False,
        encoding="utf-8-sig",
    )

    raw_metrics = evaluate_score(valid["is_trade"], valid["raw_score"], prefix="raw_")
    cal_metrics = evaluate_score(valid["is_trade"], valid["calibrated_cvr"], prefix="calibrated_")
    calibration_metrics = pd.DataFrame([{
        **raw_metrics,
        **cal_metrics,
    }])
    calibration_metrics.to_csv(OUTPUT / "calibration_metrics.csv", index=False, encoding="utf-8-sig")
    save_plot_calibration(
        valid["is_trade"],
        valid["raw_score"],
        valid["calibrated_cvr"],
    )

    topk_24 = topk_metrics(valid["is_trade"], valid["raw_score"])
    topk_24.to_csv(OUTPUT / "topk_metrics_day24.csv", index=False, encoding="utf-8-sig")
    deciles = save_plot_score_deciles(valid)
    deciles.to_csv(OUTPUT / "score_deciles_day24.csv", index=False, encoding="utf-8-sig")

    print("5/9 在 24 日验证集上做预算分配模拟...")
    budget = 1000.0
    cost_per_target = 0.2
    gross_margin = 50.0
    relative_uplift = 0.10
    n_targets = int(budget / cost_per_target)

    policy = simulate_policy(
        valid=valid,
        score_col="calibrated_cvr",
        n_targets=n_targets,
        cost_per_target=cost_per_target,
        gross_margin=gross_margin,
        relative_uplift=relative_uplift,
    )
    policy.insert(0, "assumption", "cost=0.2, margin=50, uplift=10%")
    policy.to_csv(OUTPUT / "budget_policy.csv", index=False, encoding="utf-8-sig")

    sensitivity = budget_sensitivity(
        valid=valid,
        n_targets=n_targets,
        cost_per_target=cost_per_target,
        gross_margin=gross_margin,
        relative_uplifts=[0.05, 0.10, 0.20],
    )
    sensitivity.to_csv(OUTPUT / "budget_sensitivity.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(8, 4))
    plt.bar(policy["policy"], policy["net_value"])
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("预期净收益（假设情境）")
    plt.title("随机定向 vs 模型定向")
    plt.tight_layout()
    plt.savefig(OUTPUT / "budget_policy_comparison.png", dpi=160)
    plt.close()

    print("6/9 训练最终模型并给 Test B 评分...")
    final_train = walk.copy()
    final_model = build_model()
    final_model.fit(final_train[FEATURES], final_train["is_trade"])

    test_raw = pd.read_csv(TEST_B_PATH, sep=" ")
    test_raw = add_base_features(test_raw)
    test = add_history_features(test_raw, raw[raw["day"] < 25])
    test["raw_score"] = final_model.predict_proba(test[FEATURES])[:, 1]
    test["calibrated_cvr"] = calibrator.predict(test["raw_score"])

    test_scores = test[["instance_id", "raw_score", "calibrated_cvr"]].copy()
    test_scores = test_scores.sort_values("calibrated_cvr", ascending=False).reset_index(drop=True)
    test_scores["rank"] = np.arange(1, len(test_scores) + 1)
    test_scores["top10pct_flag"] = test_scores["rank"] <= int(len(test_scores) * 0.1)
    test_scores.to_csv(OUTPUT / "test_intent_scores.csv", index=False, encoding="utf-8-sig")

    print("7/9 生成 SHAP 解释...")
    shap_table = create_shap_outputs(final_model, valid, sample_size=500)

    print("8/9 建立 SQLite 指标库...")
    build_sql_layer(daily, time_metrics, deciles, topk_24, policy, sensitivity)

    print("9/9 写入项目摘要...")
    summary = {
        "project": "搜索广告高意向流量识别与预算分配策略分析",
        "validation": "time-based walk-forward (22/23/24 Sep)",
        "features": FEATURES,
        "final_metrics_day24": calibration_metrics.iloc[0].to_dict(),
        "topk_day24": topk_24.to_dict(orient="records"),
        "budget_assumptions": {
            "budget": budget,
            "cost_per_target": cost_per_target,
            "gross_margin": gross_margin,
            "relative_uplift": relative_uplift,
            "n_targets": n_targets,
        },
        "sql_db": DB_PATH.relative_to(ROOT).as_posix(),
        "test_score_rows": len(test_scores),
        "shap_top10": shap_table.head(10).to_dict(orient="records"),
    }
    (OUTPUT / "project_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    print("项目完成：", OUTPUT)
    print("核心指标：")
    print(calibration_metrics.to_string(index=False))
    print("\n预算策略：")
    print(policy.to_string(index=False))


if __name__ == "__main__":
    main()
