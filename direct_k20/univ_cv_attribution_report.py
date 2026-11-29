"""Write the two-table report for the UNIV frozen-prediction attribution."""

from pathlib import Path


METRICS = ("JADE", "JFDE", "minADE", "minFDE")
GROUPS = {"all": "全体", "N9plus": "N≥9"}
MODELS = {"cv": "纯匀速", "S16": "原生 S16", "hybrid": "19 条学习轨迹＋1 条匀速"}


def _number(value, digits=4):
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}"


def _accuracy_table(rows):
    lines = [
        "| 分组 | 窗数／人次 | 预测 | K | JADE（m） | JFDE（m） | minADE（m） | minFDE（m） |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    by_key = {(row["group"], row["model"]): row for row in rows}
    for group, group_label in GROUPS.items():
        for model, model_label in MODELS.items():
            row = by_key[group, model]
            scores = " | ".join(_number(row[f"{metric}_m"], 9) for metric in METRICS)
            lines.append(
                f"| {group_label} | {row['windows']:,}／{row['agents']:,} | "
                f"{model_label} | {row['K']} | {scores} |"
            )
    return "\n".join(lines)


def _attribution_table(rows):
    lines = [
        "| 分组 | 窗数 | `C<S` | `C=S` | `C>S` | 匀速胜窗平均领先（cm） | S16 胜窗平均领先（cm） | `R<C` 窗数 | 学习胜窗平均挽回（cm） | 学习轨迹全组平均贡献（cm） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_group = {row["group"]: row for row in rows}
    for group, label in GROUPS.items():
        row = by_group[group]
        lines.append(
            f"| {label} | {row['windows']:,} | {row['cv_wins']:,} | {row['ties']:,} | "
            f"{row['s16_wins']:,} | {_number(row['cv_win_mean_margin_cm'])} | "
            f"{_number(row['s16_win_mean_margin_cm'])} | {row['retained_wins']:,} | "
            f"{_number(row['retained_win_mean_salvage_cm'])} | "
            f"{_number(row['retained_all_mean_salvage_cm'])} |"
        )
    return "\n".join(lines)


def write_report(path, accuracy, attribution, receipt):
    """Render the measured tables and their frozen-scoring provenance."""
    dense_cv = next(row for row in accuracy if row["group"] == "N9plus" and row["model"] == "cv")
    dense = next(row for row in attribution if row["group"] == "N9plus")
    lead = (
        f"UNIV 密集组纯匀速 JFDE 为 **{dense_cv['JFDE_m']:.6f} m**。"
        f"纯匀速在 **{dense['cv_wins']:,}/{dense['windows']:,} 窗**优于原 S16。"
        f"保留的学习轨迹在其胜出的 **{dense['retained_wins']:,} 窗**中，"
        f"平均挽回 **{dense['retained_win_mean_salvage_cm']:.4f} cm**。"
    )
    verification = ["逐窗核验 H＝min(C, R)。两套 K20 的各组四项指标均与归档回放核对。"]
    if receipt.get("endpoint_bitwise_equal"):
        verification.append(
            "S16 与 19＋1 各自的逐槽端点在五个种子间逐位一致。"
            "终点胜负只按真实窗口统计，密集组分母为 907。"
        )
    if receipt.get("max_h_identity_error_m") is not None:
        verification.append(f"H 恒等式最大绝对误差为 {receipt['max_h_identity_error_m']:.9g} m。")
    if receipt.get("max_archived_metric_difference_m") is not None:
        verification.append(
            f"归档 K20 指标复算最大绝对差为 {receipt['max_archived_metric_difference_m']:.9g} m。"
        )
    if receipt.get("max_cv_k1_attribution_difference_m") is not None:
        verification.append(
            "原生 K1 的 JFDE 与按 K20 逐槽归约所得 C 的最大绝对差为 "
            f"{receipt['max_cv_k1_attribution_difference_m']:.9g} m。"
        )
    if receipt.get("prediction_pairs") is not None:
        verification.append(f"共复核 {receipt['prediction_pairs']:,} 个窗口与种子配对。")
    if receipt.get("elapsed_seconds") is not None:
        verification.append(f"本次缓存核验和评分用时 {receipt['elapsed_seconds']:.2f} 秒。")
    sections = [
        "# UNIV 封存匀速与学习轨迹归因",
        lead,
        "本轮是对既有探索性测试的事后解释。原开发验收保留 FAIL。"
        "评分读取 S16 和 19＋1 的封存轨迹，纯匀速取 19＋1 的零基槽 3。"
        "训练更新、新增模型推理和 DDIM 调用均为 0。",
        "## 三种预测的实际误差",
        "每个种子独立评分后取五种子均值。JADE 与 JFDE 分别为整窗选择一个共享槽，按窗等权。"
        "minADE 与 minFDE 分别为每人选择最佳槽，按有效人次加权。",
        _accuracy_table(accuracy),
        "## 逐窗 JFDE 胜负与学习轨迹贡献",
        "C 为纯匀速槽的整场末帧误差，S 为原 20 个学习槽的最佳误差，"
        "R 为去掉原槽 3 后保留的 19 个学习槽的最佳误差，H 为封存 19＋1 的最佳误差。"
        "C 与 S 的胜负用未舍入值比较。旧报告的 201 个密集持平窗比较的是 H 与 S。",
        _attribution_table(attribution),
        "匀速和 S16 的平均领先分别在 `C<S`、`C>S` 窗中计算。"
        "学习轨迹胜窗限定为 `R<C`，表中挽回量为 C−H。全组平均贡献使用该组全部窗口。"
        "最佳槽由真值在评分时选出，结果衡量候选集合对真实未来的覆盖能力。",
        "## 核验与归档",
        "".join(verification),
        "[误差汇总](ACCURACY.csv) · [归因汇总](ATTRIBUTION.csv) · "
        "[匿名逐窗 C/S/R/H](PER_WINDOW.csv) · [逐种子评分](PER_SEED.csv) · [评分收据](SCORE_RECEIPT.json)",
    ]
    Path(path).write_text("\n\n".join(sections) + "\n", encoding="utf-8")
