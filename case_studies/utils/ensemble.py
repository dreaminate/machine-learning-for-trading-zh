"""基于某个模型族已登记预测集构建的均值预测集成。

如果案例研究要说明模型族内部的选择结果只是噪声，就需要一个不进行选择的对象：
将模型族的全部成员组合成一个排序，作为独立预测集登记，使回测阶段、cohort 分析
和 holdout 都能像读取模型一样读取它。

``nasdaq100_microstructure`` 正是要说明这一点的案例，也是本模块存在的原因。该案例
展示的 carrier 是经过正则化的 LightGBM 配置预测均值，但仓库中此前没有任何流程生成
它：三本笔记本读取 ``family == 'ensemble'``，却没有笔记本写入这种预测，而所有
注册表中相应记录数均为零。

成员集合从注册表中的实际记录解析，而非手动列出，因此不会与案例研究实际拟合的配置
不一致。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import polars as pl

# 预设未声明 `num_leaves` 时，LightGBM 自身采用的默认值。这里显式写出，而不在运行时
# 从库中读取：成员集合是集成定义的一部分，因此库默认值变化应在此暴露为不一致，
# 而不应悄然生成一个沿用相同名称、成员却不同的集成。
LIGHTGBM_DEFAULT_NUM_LEAVES = 31

# 规范预测 schema，即 `normalize_prediction_columns` 将每个模型族的数据框统一重命名
# 为的列结构：gbm 本身已使用这些名称，序列模型族则使用 `fold`/`prediction`/`actual`；
# 若集成使用某一模型族的列名，便无法与其他模型族的结果并列读取。
KEY_COLUMNS = ("fold_id", "symbol", "timestamp")
SCORE_COLUMN = "y_score"
TRUTH_COLUMN = "y_true"


def member_num_leaves(config_name: str) -> int:
    """返回 LightGBM 预设实际训练使用的 `num_leaves`，无论显式声明还是采用默认值。"""
    from case_studies.utils.registry.specs import load_preset

    preset = load_preset("gbm", config_name)
    params = preset.get("params") or {}
    declared = params.get("num_leaves")
    return int(declared) if declared is not None else LIGHTGBM_DEFAULT_NUM_LEAVES


def admissible_prediction_hashes(case_dir: Path) -> set[str]:
    """返回本案例阶段在目录层面可使用的预测身份。

    预测必须完整、其身份须能被当前 schema 识别，且不能属于该总体中已退役的代际。
    这是 `14_backtest.py` 应用的*第一层*筛选；单独使用时范围仍宽于扫描实际处理的
    候选池：笔记本还会根据注册表中的总体发布内容及横截面覆盖率进一步筛选，调用
    `prediction_members_in_force` 完成这一步。该函数需要已打开的 study，因此不能
    在此组合调用。2026-09-13 的 nasdaq 运行中，两者分别为 784 行和 162 行。

    因而这是最低限度的筛选，而非扫描规则；调用方若基于该结果进行平均、排名或发布，
    就会使用扫描可能已拒绝的记录。`14_backtest.py` 中的集成正是因此传入自己的
    `SWEPT_POOL`；此默认范围用于没有扫描池可对齐的调用方。
    """
    from case_studies.research import prediction_rows_at, superseded_members_at

    retired = superseded_members_at(case_dir)
    catalog = prediction_rows_at(case_dir)
    return set(
        catalog.filter(pl.col("complete") & ~pl.col("prediction_hash").is_in(list(retired)))
        .get_column("prediction_hash")
        .to_list()
    )


def resolve_members(
    case_dir: Path,
    *,
    label: str,
    family: str = "gbm",
    split: str = "validation",
    max_num_leaves: int | None = None,
    admissible: set[str] | None = None,
) -> pl.DataFrame:
    """返回每个符合条件的配置所用预测集，每个配置一行。

    对每个配置，在允许的记录中取其**最后一个**检查点。其他选择方式，例如取验证集
    指标最好的检查点，就会在最终评估集成的窗口上进行选择，而集成的设计目的正是避免
    这种做法。

    应用最后检查点规则前，会先用 ``admissible`` 限定候选项；默认值为
    :func:`admissible_prediction_hashes`。这一限制实际上不可省略：重新拟合后，
    注册表仍会保留已退役代际的记录，而配置名称标识配置本身，并不标识其某一代。
    若将两个代际的记录按配置名分组，就会选取检查点值较大的那条记录；因此，若
    重新拟合缩短了运行，集成就会错误地使用已退役代际的预测，而下游不会发现：
    成员列表仍会显示正确的配置名，实际预测却来自错误的代际。

    此筛选是必要条件，但并不充分。它会剔除注册表已退役的代际，但同一配置的两个
    代际也可能同时处于有效状态：总体分别命名，因此第二次训练若以另一个名称发布，
    并不会使任何旧代际退役。检查点编号无法在它们之间作出判定。它是训练进度坐标，
    而非代际编号——重新拟合若缩短了运行，*较旧*代际反而会有较大的检查点值；两次
    使用相同计划的运行则检查点值相同，无法区分。因此，若某配置解析出多个有效的
    ``training_hash``，此处会列出它们并报错，而不会按没有意义的顺序擅自决定。静默
    决定的缺陷与平均已退役预测相同，都会让产生预测的注册表状态不可见。

    返回 ``config_name``、``training_hash``、``prediction_hash``、
    ``checkpoint_value``、``num_leaves`` 列，并按 ``config_name`` 排序，
    使成员列表及已登记的规格在不同调用之间保持稳定。
    """
    if admissible is None:
        admissible = admissible_prediction_hashes(case_dir)
    db = sqlite3.connect(f"file:{case_dir / 'run_log' / 'registry.db'}?mode=ro", uri=True)
    try:
        rows = db.execute(
            """
            SELECT t.config_name, t.training_hash, p.prediction_hash, p.checkpoint_value
            FROM prediction_sets p
            JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE t.family = ? AND t.label = ? AND p.split = ?
            """,
            (family, label, split),
        ).fetchall()
    finally:
        db.close()
    if not rows:
        msg = (
            f"no {family} prediction sets for {label!r} at split {split!r} in "
            f"{case_dir}; the ensemble has nothing to average"
        )
        raise ValueError(msg)
    offered = len(rows)
    rows = [row for row in rows if row[2] in admissible]
    if not rows:
        msg = (
            f"all {offered} {family} prediction sets for {label!r} at split {split!r} are "
            "incomplete or belong to a retired generation, so none may enter an ensemble"
        )
        raise ValueError(msg)

    frame = pl.DataFrame(
        rows,
        schema={
            "config_name": pl.String,
            "training_hash": pl.String,
            "prediction_hash": pl.String,
            "checkpoint_value": pl.Int64,
        },
        orient="row",
    )
    frame = frame.with_columns(
        pl.col("config_name")
        .map_elements(member_num_leaves, return_dtype=pl.Int64)
        .alias("num_leaves")
    )
    if max_num_leaves is not None:
        frame = frame.filter(pl.col("num_leaves") <= int(max_num_leaves))
        if frame.is_empty():
            msg = (
                f"every {family} configuration for {label!r} trains at more than "
                f"{max_num_leaves} leaves, so the ensemble has no members"
            )
            raise ValueError(msg)
    ambiguous = (
        frame.group_by("config_name")
        .agg(pl.col("training_hash").unique().alias("training_hashes"))
        .filter(pl.col("training_hashes").list.len() > 1)
        .sort("config_name")
    )
    if not ambiguous.is_empty():
        named = "; ".join(
            f"{row['config_name']} -> {sorted(row['training_hashes'])}"
            for row in ambiguous.iter_rows(named=True)
        )
        msg = (
            f"{ambiguous.height} {family} configuration(s) for {label!r} resolve to more "
            f"than one live training run, so which generation the ensemble averages is "
            f"undecided: {named}. Retire the generation that is no longer current, or pass "
            "an `admissible` set that holds one of them"
        )
        raise ValueError(msg)
    return (
        frame.sort("config_name", "checkpoint_value")
        .group_by("config_name", maintain_order=True)
        .last()
        .sort("config_name")
    )


def mean_forecast(case_study: str, prediction_hashes: list[str]) -> pl.DataFrame:
    """按键对成员预测求均值，生成一个预测数据框。

    每个成员都必须覆盖完全相同的键。若某成员仅覆盖其中一部分，它就会在缺失的行上
    用更少的预测求均值，导致部分行的集成宽度不同于其他行，报告的成员数却只有一个。
    若覆盖范围不一致，此处会报错，而不会填充、删除数据，或交给连接操作自行决定。

    成员预测逐个累加到当前总和，而不先堆叠再分组。在本案例中，每个成员包含五到七
    百万行，共有十二个成员；若只为求和就堆叠成数据框，它会比笔记本中的其他对象大
    一个数量级。上方的键检查正是按位置求和的依据：两个数据框按相同键排序且包含
    相同键时，行就彼此对齐。
    """
    from case_studies.utils.backtest_runner import normalize_prediction_columns
    from case_studies.utils.registry import read_predictions

    if len(prediction_hashes) < 2:
        msg = f"a mean forecast needs at least two members, got {len(prediction_hashes)}"
        raise ValueError(msg)

    total: pl.DataFrame | None = None
    for p_hash in prediction_hashes:
        frame = normalize_prediction_columns(read_predictions(case_study, p_hash))
        missing = [c for c in (*KEY_COLUMNS, SCORE_COLUMN, TRUTH_COLUMN) if c not in frame.columns]
        if missing:
            msg = f"prediction set {p_hash} is missing {missing}; columns: {frame.columns}"
            raise ValueError(msg)
        frame = frame.select(*KEY_COLUMNS, TRUTH_COLUMN, SCORE_COLUMN).sort(KEY_COLUMNS)
        if frame.select(KEY_COLUMNS).is_duplicated().any():
            msg = f"prediction set {p_hash} carries duplicate {list(KEY_COLUMNS)} keys"
            raise ValueError(msg)
        if total is None:
            total = frame
            continue
        if frame.height != total.height or not frame.select(KEY_COLUMNS).equals(
            total.select(KEY_COLUMNS)
        ):
            msg = (
                f"member {p_hash} covers {frame.height} keys against {total.height} for "
                f"{prediction_hashes[0]}; the members of a mean forecast must cover the "
                "same rows"
            )
            raise ValueError(msg)
        total = total.with_columns(
            (pl.col(SCORE_COLUMN) + frame.get_column(SCORE_COLUMN)).alias(SCORE_COLUMN)
        )

    assert total is not None
    return total.with_columns(pl.col(SCORE_COLUMN) / len(prediction_hashes))


def ensemble_training_spec(
    member_spec_json: str,
    *,
    members: pl.DataFrame,
    method: str,
    config_name: str,
    provenance: dict[str, Any],
) -> dict:
    """根据一个成员的已解析规格构建集成训练规格。

    集成本身不进行拟合：它没有自己的模型、轮次或折。它拥有的是各成员的输入，
    因而集成身份必须由这些输入确定：相同的特征、相同的折计划、相同的标签制品、
    相同的预期键。直接从一个成员派生，而不重新构造这些输入，才能保证二者一致；
    :func:`mean_forecast` 中的成员键检查则确保所有成员都与该成员一致。

    规格中的模型块由成员列表本身取代，并按预测哈希列出成员。这样，成员不同的两个
    集成会拥有不同身份；重新拟合某个成员会改变其哈希，进而改变集成哈希，与其他
    模型族的行为一致。
    """
    member = json.loads(member_spec_json)
    computation = dict(member["computation"])
    for key in ("model", "checkpoint_schedule", "runtime_identity", "source_identity"):
        computation.pop(key, None)
    computation["ensemble"] = {
        "method": method,
        "member_family": "gbm",
        "n_members": int(members.height),
        "members": [
            {
                "config_name": row["config_name"],
                "prediction_hash": row["prediction_hash"],
                "checkpoint_value": row["checkpoint_value"],
                "num_leaves": row["num_leaves"],
            }
            for row in members.sort("config_name").iter_rows(named=True)
        ],
    }
    computation["source_identity"] = {"ensemble_builder": 1}
    return {
        "identity_version": member["identity_version"],
        "resolved_spec_schema": member["resolved_spec_schema"],
        "family": "ensemble",
        "label": member["label"],
        "seed": member["seed"],
        "config_name": config_name,
        "execution_tier": member["execution_tier"],
        "computation": computation,
        "provenance": provenance,
    }


def load_ensemble_declaration(case_study: str) -> dict | None:
    """返回案例研究 setup.yaml 中顶层的 ``ensemble`` 配置块。

    若案例研究未声明该块，则返回 ``None``；除 ``nasdaq100_microstructure`` 外，
    目前所有案例均未声明。此处一次性检查必需键，而不在每次使用时重复检查：否则，
    若键名拼错，就会采用默认值，并以声明的名称构建出另一个集成。
    """
    from case_studies.utils.sweep_config import _load_setup

    block = (_load_setup(case_study) or {}).get("ensemble")
    if block is None:
        return None
    required = (
        "member_family",
        "max_num_leaves",
        "method",
        "config_name",
        "checkpoint",
        "featured_scheme",
        "universe_filter",
    )
    missing = [k for k in required if block.get(k) is None]
    if missing:
        msg = (
            f"the `ensemble` block in case_studies/{case_study}/config/setup.yaml is "
            f"missing {missing}; every key is part of what the ensemble is, so none of "
            "them has a default"
        )
        raise KeyError(msg)
    if str(block["method"]) != "mean_forecast":
        msg = f"unsupported ensemble method {block['method']!r}; only mean_forecast exists"
        raise ValueError(msg)
    if str(block["checkpoint"]) != "last":
        msg = (
            f"unsupported ensemble checkpoint rule {block['checkpoint']!r}; only `last` "
            "exists, because any other rule selects on the validation window"
        )
        raise ValueError(msg)
    return dict(block)


def rekey_holdout_spec(study, spec: dict[str, Any], *, validation_spec: dict[str, Any]) -> None:
    """拒绝为集成重设 holdout 键，并说明所需实现。

    ``build_holdout_training_spec`` 通过模型适配器注册表调度至此。此模块已注册，因此
    报错会指出对应模型族，而非笼统地提示“模型适配器不受支持”。目前拒绝才是如实的
    回答：集成本身未经拟合，因此没有可在此重设键并应用到 holdout 折上的模型；holdout
    预测应是成员各自的 *holdout* 预测均值，而非对此规格所描述模型的重新拟合。

    若要生成该预测，必须通过每个成员所属模型族的钩子分别重设键并重新拟合，然后求
    均值；这会在 `18_holdout_predictions` 声明只承载一个配置的窗口上，生成十二个
    训练身份和一个集成身份。这需要实现一个阶段流程，而非添加一个钩子，目前尚未编写。
    """
    members = (validation_spec.get("computation", {}).get("ensemble") or {}).get("members") or []
    msg = (
        "an ensemble has no fit to re-key onto the holdout fold. Its holdout forecast is the "
        f"mean of its {len(members)} members' holdout forecasts, so each member has to be "
        "re-keyed and re-fitted through its own family's hook and the results averaged under a "
        "new ensemble identity. No stage does that yet, and this hook cannot: it is handed one "
        "specification and returns one. If the ensemble has been selected as the carrier, the "
        "holdout stage is what needs writing, not this function."
    )
    raise NotImplementedError(msg)
