"""描述生产阶段刚写出的产物统计特征及覆盖率。

在生成产物的笔记本末尾，针对即将写出的数据帧回答三个问题：

1. **数据量是否符合预期？** 只问“已有行是否非空”并不足够：阶段原本应输出一百万行，却只输出一千
   行时，仍可能报告没有缺失值，但结果显然不完整。``coverage_against`` 会将已产出的键与调用方
   声明的范围进行比较。
2. **各列包含什么？** ``profile_columns`` 为每列生成一行，记录空值、零值、非有限值、不同值数量、
   分位数和尾部比率。
3. **哪些内容异常？** ``flag_columns`` 标记跨过阈值的统计行，并附上原因。

本模块中的函数都不会抛出异常。收益列中 0.5 的零值比例可能是缺陷，二元方向标签中的同一比例
则可能正确；价格列中 45% 的空值比例可能是缺陷，依赖两个到期日的期限结构特征中出现同样比例
则可能是预期现象。只有笔记本作者知道应如何判断，因此此处展示数值，由作者在文字说明中签署。
真正会拒绝继续执行的门禁位于 ``coverage.py`` 和 ``notebook_contracts.py``。

输入和输出均为 Polars；只有调用方需要在可视化边界处理数据时才使用 Pandas。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl

__all__ = [
    "coverage_against",
    "cross_sectional_dispersion",
    "explain_missing",
    "flag_columns",
    "label_universe",
    "profile_columns",
    "quality_report",
    "render_cross_sectional_dispersion",
    "render_quality_report",
]

#: 报告每个数值列的分位数。最外侧一对用于显示重尾；中间三个用于呈现分布形状。
DEFAULT_QUANTILES: tuple[float, ...] = (0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999)

#: 提示阈值。特意设得较宽松，用于决定提醒读者查看哪些内容，而不是判定是否可接受。各笔记本可通过
#: 传入自定义阈值收紧规则。
DEFAULT_RULES: dict[str, float] = {
    "null_share": 0.20,
    "zero_share": 0.60,
    "tail_ratio": 25.0,
}


def _numeric_columns(frame: pl.DataFrame, exclude: Sequence[str]) -> list[str]:
    excluded = set(exclude)
    return [c for c, dtype in frame.schema.items() if dtype.is_numeric() and c not in excluded]


def profile_columns(
    frame: pl.DataFrame,
    *,
    key_columns: Sequence[str] = (),
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> pl.DataFrame:
    """每个数值列返回一行：说明数据量和分布形状。

    排除 ``key_columns``——标的 ID 或折索引没有值得报告的分布。非有限值和空值分别计数：空值表示
    观测缺失，无穷值则表示计算结果溢出；即使大多数下游代码对二者处理相同，它们的成因仍不同。

    ``tail_ratio`` 为 ``|q99.9| / |q75|``，这是无量纲指标，可用于识别极端值比主体分布高出若干
    数量级的列。若分母为零，则该值记为空而不是无穷大，以便整列仍可排序。
    """
    columns = _numeric_columns(frame, key_columns)
    if not columns:
        return pl.DataFrame(schema={"column": pl.String})

    rows: list[dict[str, object]] = []
    height = frame.height
    for name in columns:
        series = frame[name]
        finite = series.drop_nulls()
        n_nonfinite = int(finite.is_infinite().sum() or 0) + int(finite.is_nan().sum() or 0)
        clean = finite.filter(finite.is_finite())
        row: dict[str, object] = {
            "column": name,
            "rows": height,
            "n_null": int(series.null_count()),
            "null_share": series.null_count() / height if height else None,
            "n_nonfinite": n_nonfinite,
            "n_zero": int((clean == 0).sum() or 0),
            "zero_share": (float((clean == 0).sum() or 0) / clean.len()) if clean.len() else None,
            "n_distinct": int(clean.n_unique()),
            "constant": clean.n_unique() <= 1 if clean.len() else None,
            "mean": float(clean.mean()) if clean.len() else None,
            "std": float(clean.std()) if clean.len() > 1 else None,
        }
        for q in quantiles:
            row[f"q{q:g}"] = float(clean.quantile(q)) if clean.len() else None
        body = row.get("q0.75")
        tail = row.get("q0.999")
        row["tail_ratio"] = (
            abs(tail) / abs(body) if body not in (None, 0) and tail is not None else None
        )
        rows.append(row)
    return pl.DataFrame(rows)


def coverage_against(
    produced: pl.DataFrame,
    expected: pl.DataFrame,
    *,
    keys: Sequence[str],
) -> dict[str, pl.DataFrame]:
    """衡量该阶段实际产出了多少已声明范围内的数据。

    ``expected`` 是调用方声明此阶段应为其生成一行的范围，例如限制在某折验证窗口内的标签产物、
    交易日历与标的池的组合，或模型进行评分的特征面板。比较之前，会将两个数据帧都缩减为互不
    重复的 ``keys``，因此输入帧含有额外列也没关系。

    返回包含计数的 ``summary``，以及记录具体键元组的 ``missing`` 和 ``unexpected``。键元组有助
    于理解计数含义：一部分标的完全缺失，与所有标的都缺少最初几周，会产生相同的百分比；前者
    表示标的范围受限，后者表示预热期。按实体列对 ``missing`` 分组即可区分二者。
    """
    key_list = list(keys)
    mismatched = [
        (k, expected.schema[k], produced.schema[k])
        for k in key_list
        if expected.schema[k] != produced.schema[k]
    ]
    if mismatched:
        detail = "; ".join(
            f"{k}: expected {want} but produced {got}" for k, want, got in mismatched
        )
        raise ValueError(
            "key dtypes differ between the produced frame and the declared universe, so "
            f"every row would read as missing - {detail}. Cast explicitly in the notebook: "
            "a silent cast here is how a Date label artifact and a Datetime prediction set "
            "come to report full coverage of nothing."
        )
    got = produced.select(key_list).unique()
    want = expected.select(key_list).unique()
    missing = want.join(got, on=key_list, how="anti")
    unexpected = got.join(want, on=key_list, how="anti")
    summary = pl.DataFrame(
        [
            {
                "expected": want.height,
                "produced": got.height,
                "missing": missing.height,
                "unexpected": unexpected.height,
                "coverage": (want.height - missing.height) / want.height if want.height else None,
            }
        ]
    )
    return {"summary": summary, "missing": missing, "unexpected": unexpected}


def flag_columns(
    profile: pl.DataFrame,
    *,
    rules: dict[str, float] | None = None,
) -> pl.DataFrame:
    """返回读者需要查看的统计行，并附上标记原因。

    标记表示需要补充一句解释，不代表失败。每条规则都是 ``profile`` 中某列的上限；若某列没有超过
    任何规则，就不会出现在结果中。非有限值和常数列始终标记，因为二者都需要明确说明其含义。
    """
    active = DEFAULT_RULES | (rules or {})
    reasons: list[pl.Expr] = [
        pl.when(pl.col("n_nonfinite") > 0)
        .then(pl.format("{} non-finite values", pl.col("n_nonfinite")))
        .otherwise(None),
        pl.when(pl.col("constant")).then(pl.lit("constant over every row")).otherwise(None),
    ]
    for column, ceiling in active.items():
        if column not in profile.columns:
            continue
        reasons.append(
            pl.when(pl.col(column) > ceiling)
            .then(pl.format(f"{column} {{}} above {ceiling:g}", pl.col(column).round(4)))
            .otherwise(None)
        )
    flagged = profile.with_columns(pl.concat_list(reasons).list.drop_nulls().alias("flags")).filter(
        pl.col("flags").list.len() > 0
    )
    return flagged.select(
        "column", pl.col("flags").list.join("; ").alias("why"), pl.exclude("column", "flags")
    )


def quality_report(
    frame: pl.DataFrame,
    *,
    name: str,
    key_columns: Sequence[str] = (),
    expected: pl.DataFrame | None = None,
    keys: Sequence[str] | None = None,
    rules: dict[str, float] | None = None,
    entity: str | Sequence[str] | None = None,
    session: str | None = None,
    expected_missing: dict[str, MissingExpectation] | None = None,
) -> dict[str, pl.DataFrame]:
    """返回统计概况、标记、覆盖率，以及（若已声明短缺原因）相应说明。

    ``entity`` 和 ``session`` 指定键的两个维度；实体由多个字段组成时，``entity`` 可以传入字段序列，
    例如以标的和合约构成键的期权合约，或以产品和持仓位置构成键的期货曲线。提供这两个维度后，
    会通过 ``explain_missing`` 对缺失键分类，并由 ``expected_missing`` 声明机制能够解释哪些位置，
    从而区分设计造成的短缺与实际缺陷。若不提供这两项，报告仍会提供覆盖率计数，但笔记本就只能
    在没有说明原因的情况下断言某个百分比可以接受。

    返回数据帧而不是直接打印，让笔记本决定如何展示，并在其周围撰写签署说明。
    """
    profile = profile_columns(frame, key_columns=key_columns)
    report: dict[str, pl.DataFrame] = {
        "profile": profile,
        "flags": flag_columns(profile, rules=rules),
    }
    if expected is not None:
        coverage = coverage_against(frame, expected, keys=keys or list(key_columns))
        report.update({f"coverage_{part}": value for part, value in coverage.items()})
        if entity is not None and session is not None and coverage["missing"].height:
            explanation = explain_missing(
                coverage["missing"],
                frame,
                entity=entity,
                session=session,
                expected=expected_missing,
            )
            report.update({f"missing_{part}": value for part, value in explanation.items()})
    report["name"] = name
    return report


def cross_sectional_dispersion(
    frame: pl.DataFrame,
    *,
    value: str,
    entity: str = "symbol",
    session: str = "timestamp",
    eps: float | None = None,
) -> dict:
    """该预测在每个决策时点是否能区分不同标的？

    ``profile_columns`` 无法回答这个问题。其 ``constant`` 标记根据整列计算 ``n_unique() <= 1``，
    因此某个预测若在每个时间戳内都为常数、只在不同时间戳之间漂移，仍会被统计为有变化。这样的
    预测恰好无法排序：据此构建的 top-k 组合只会建立一次持仓，之后从不替换，交易次数介于零次和两次
    之间，成本极低，还可能凭借几乎不交易而登上由成本主导的排行榜。

    因此，离散程度必须在每个 ``session`` 内、跨 ``entity`` 衡量；若标准差小于或等于 ``eps``，
    即判为退化。这一条规则涵盖两种情形：完全不变的横截面标准差为零；正则化拟合若留下浮点噪声
    而非精确常数，则数值处于 1.95e-17 至 2.02e-17。该范围来自所有九个注册表中的 24 条次正规
    数值记录；最小的真实数值为 1.69e-03。

    起初还加入了 ``n_distinct == 1`` 条件，之后将其删除：变异检查表明它没有作用，因为它捕获的每
    个横截面也都已被标准差条件捕获。仍会报告 ``n_distinct``，因为读者查看被标记的时段时，需要
    知道它属于哪种情形。

    ``eps`` 默认使用注册表退化判定所采用的相同常量；通过导入而不是另行重述，避免两处规则漂
    移。由于 stage-02 笔记本会加载本模块，且本模块在模块级刻意只依赖 polars，因此该导入会延迟
    执行。

    返回 ``per_session``（每个决策时点一行）和 ``summary``。**本函数不会抛出异常**，与本模块其
    他函数保持一致：预测集在 500 个时间戳中的 3 个时点无法排序，可能是缺陷，也可能只是遇到三个
    假日；只有笔记本作者知道原因。会拒绝继续执行的门禁位于 ``notebook_contracts.degenerate_prediction_sql``。
    """
    if eps is None:
        from case_studies.utils.notebook_contracts import _DEGENERATE_IC_EPS

        eps = _DEGENERATE_IC_EPS

    missing = [c for c in (value, entity, session) if c not in frame.schema]
    if missing:
        raise KeyError(f"frame has no column(s) {missing}; it carries {sorted(frame.schema)}")

    per_session = (
        frame.select(session, entity, value)
        .drop_nulls(value)
        .group_by(session)
        .agg(
            n_entities=pl.len(),
            n_distinct=pl.col(value).n_unique(),
            std=pl.col(value).std(),
            spread=pl.col(value).max() - pl.col(value).min(),
        )
        .with_columns(
            # 某个时段只有一个实体，并不表示排名失败，而是该时段没有可排名的对象。若将其标记为退化，
            # 就会把资产池缩减到一个标的误报为模型缺陷。
            degenerate=(pl.col("n_entities") > 1) & (pl.col("std").fill_null(0.0) <= eps),
        )
        .sort(session)
    )

    rankable = per_session.filter(pl.col("n_entities") > 1)
    n_degenerate = int(per_session.get_column("degenerate").sum())
    summary = {
        "value": value,
        "n_sessions": per_session.height,
        "n_rankable_sessions": rankable.height,
        "n_degenerate": n_degenerate,
        "share_degenerate": (n_degenerate / rankable.height) if rankable.height else None,
        "min_std": float(rankable.get_column("std").min()) if rankable.height else None,
        "median_std": float(rankable.get_column("std").median()) if rankable.height else None,
        "eps": eps,
    }
    return {"per_session": per_session, "summary": summary}


#: 这些渲染函数打印的数据帧统一使用此表格宽度。Polars 默认宽度为 80 个字符，会把 19 列统计表
#: 折成难以阅读的多段内容；这张表本应一目了然，80 个字符不足以呈现。笔记本输出区域足够宽。
WIDE = 240


def render_quality_report(report: dict, *, max_rows: int = 80) -> None:
    """按笔记本读者需要的顺序打印 ``quality_report``：先说明短缺。

    首先显示覆盖率，因为其他表格无法回答这个问题——即使每列的统计特征都正常，覆盖范围只有整
    个资产池的十分之一，结果仍然不完整。若短缺已有分类，就将说明与其并列展示，并单独报告剩余
    未解释数量；“覆盖率为 76%”和“覆盖率为 76%，全部来自已声明的 252 个时段估计预热期，没有未
    解释缺失”占比相同，但结论不同。随后显示需要签署说明的标记摘要，最后显示完整统计概况。
    """
    print(f"=== {report['name']} ===")

    summary = report.get("coverage_summary")
    if summary is not None:
        row = summary.row(0, named=True)
        share = "n/a" if row["coverage"] is None else f"{row['coverage']:.2%}"
        print(
            f"coverage {share}: {row['produced']:,} of {row['expected']:,} declared keys, "
            f"{row['missing']:,} missing, {row['unexpected']:,} unexpected"
        )
        explained = report.get("missing_summary")
        if explained is not None and explained.height:
            print("where the missing keys sit, and what accounts for them:")
            with pl.Config(
                tbl_rows=8,
                tbl_cols=9,
                fmt_str_lengths=40,
                tbl_width_chars=WIDE,
                tbl_hide_dataframe_shape=True,
            ):
                print(explained)
            undeclared = int(explained.filter(pl.col("why") == "not declared")["n_keys"].sum() or 0)
            excess = int(explained["excess_keys"].sum() or 0)
            over = int(explained["entities_over"].sum() or 0)
            print(
                f"residual to explain: {undeclared:,} key(s) in positions no mechanism was "
                f"declared for, and {excess:,} spent past a declared budget by {over} entities"
            )
        else:
            missing = report.get("coverage_missing")
            if missing is not None and missing.height:
                # 显示每个键维度，而不只是第一个。短缺集中在少数实体，与整段时间戳都缺失，是不同的缺陷
                # ——分别对应资产池受限和数据源中断。只报告第一个键列会显示一种情况、掩盖另一种。
                for key in missing.columns:
                    per_key = missing.group_by(key).len().sort("len", descending=True)
                    print(f"  {per_key.height} distinct {key} values are short; worst:")
                    with pl.Config(tbl_rows=8, tbl_hide_dataframe_shape=True):
                        print(per_key.head(8))

    flags = report["flags"]
    if flags.height == 0:
        print("no column crossed a threshold")
    else:
        print(f"{flags.height} column(s) to speak to:")
        with pl.Config(
            tbl_rows=max_rows,
            tbl_cols=4,
            fmt_str_lengths=110,
            tbl_width_chars=WIDE,
            tbl_hide_dataframe_shape=True,
        ):
            print(flags.select("column", "why", "rows", "n_null"))

    with pl.Config(
        tbl_rows=max_rows, tbl_cols=20, tbl_width_chars=WIDE, tbl_hide_dataframe_shape=True
    ):
        print(report["profile"])


#: 声明的预期包含：机制允许每个实体缺失多少个时段，以及机制名称。预算为 ``None`` 表示无需声明
#: 每个实体的上限，例如实体整个生命周期都不在资产池中；此位置有明确原因，但不设数量上限。
MissingExpectation = tuple[int | None, str]


def explain_missing(
    missing: pl.DataFrame,
    produced: pl.DataFrame,
    *,
    entity: str | Sequence[str],
    session: str,
    expected: dict[str, MissingExpectation] | None = None,
) -> dict[str, pl.DataFrame]:
    """将缺失键拆分为机制可以解释的部分和剩余部分。

    单独看覆盖率无法得出结论。若某阶段的特征需要一年的历史数据才能生成，而样本期为五年，则前
    五分之一不需要对应行，80% 覆盖率仍表示完整；若每个标的已有报价区间中段都零散缺失相同比例
    的数据，则该阶段在相同覆盖率下就是有缺陷。二者要根据缺失键相对于该实体已产出内容的**位置**
    区分，因此本函数按以下位置分类：

    ``leading``
        早于实体首条产出记录。可能由回看期、预热期、估计窗口或晚于样本起始日的上市日期造成。
    ``trailing``
        晚于实体最后一条产出记录。可能因为远期标签的跨度超出样本尾部，或标的退市。
    ``interior``
        位于实体自身的产出区间内部，前后都有记录。任何窗口长度都无法解释这类缺失。
    ``absent``
        实体完全没有产出记录，通常表示资产池受限。这也是单看百分比最容易误判的情形：它看起来
        像所有实体的覆盖率都偏低，而不是某些实体完全没有覆盖。

    ``expected`` 声明机制在每个位置允许每个实体损失多少个时段：``{"trailing": (10, "10-session forward label horizon")}``。
    未声明的位置完全属于未解释缺失。若某实体超过预算，则超预算的键计入 ``residual``，超出数量
    计入摘要；签署时应说明这一部分，其余部分属于已声明的设计行为。
    """
    entity_cols = [entity] if isinstance(entity, str) else list(entity)
    span = produced.group_by(entity_cols).agg(
        pl.col(session).min().alias("_first"),
        pl.col(session).max().alias("_last"),
    )
    classified = (
        missing.join(span, on=entity_cols, how="left")
        .with_columns(
            pl.when(pl.col("_first").is_null())
            .then(pl.lit("absent"))
            .when(pl.col(session) < pl.col("_first"))
            .then(pl.lit("leading"))
            .when(pl.col(session) > pl.col("_last"))
            .then(pl.lit("trailing"))
            .otherwise(pl.lit("interior"))
            .alias("where")
        )
        .drop("_first", "_last")
    )

    declared = expected or {}
    per_entity = classified.group_by([*entity_cols, "where"]).len().rename({"len": "sessions"})
    rows: list[dict[str, object]] = []
    residual_frames: list[pl.DataFrame] = []
    for position in ("absent", "leading", "interior", "trailing"):
        part = per_entity.filter(pl.col("where") == position)
        if part.height == 0:
            continue
        budget, why = declared.get(position, (0, "not declared"))
        over = part.filter(pl.col("sessions") > budget) if budget is not None else part.head(0)
        excess = int((over["sessions"] - budget).sum()) if budget is not None and over.height else 0
        rows.append(
            {
                "where": position,
                "n_keys": int(part["sessions"].sum()),
                "n_entities": part.height,
                "sessions_p50": float(part["sessions"].median()),
                "sessions_max": int(part["sessions"].max()),
                "budget": budget,
                "entities_over": over.height,
                "excess_keys": excess,
                "why": why,
            }
        )
        if over.height:
            residual_frames.append(
                classified.filter(pl.col("where") == position).join(
                    over.select(entity_cols), on=entity_cols, how="semi"
                )
            )

    residual = pl.concat(residual_frames) if residual_frames else classified.head(0)
    return {
        "classified": classified,
        "per_entity": per_entity,
        "summary": pl.DataFrame(rows) if rows else pl.DataFrame(schema={"where": pl.String}),
        "residual": residual,
    }


def label_universe(
    case_dir: Path | str,
    *,
    labels: Sequence[str] | None = None,
    keys: Sequence[str] = ("symbol", "timestamp"),
) -> pl.DataFrame:
    """将案例研究标签声明的互不重复键组织为 ``expected`` 数据帧。

    特征阶段必须为这些键产出一行：如果某行有标签却没有特征，任何模型都无法对其评分。此处直接
    从标签读取范围，而不是信任阶段自己的输入；因为即使面板内部一致、没有空值，也可能缺少标签
    所声明资产池的五分之一。

    ``labels`` 指定要合并的产物；默认值为 ``labels/`` 中的所有 parquet。无论标签值是否为空，
    都会计入该行，因为当前阶段不知道后续阶段会筛选哪些标签。

    此处和 ``coverage_against`` 都不会强制转换 dtype。若标签产物中的 ``timestamp`` 类型为 ``Date``，
    而特征面板中的对应列类型为 ``Datetime``，这是真实的不一致；若将差异强制转换掉，数据帧
    就可能对完全不匹配的内容报告满覆盖率。
    """
    directory = Path(case_dir) / "labels"
    paths = (
        [directory / f"{name}.parquet" for name in labels]
        if labels is not None
        else sorted(directory.glob("*.parquet"))
    )
    frames = [
        pl.scan_parquet(path).select(list(keys)).unique().collect()
        for path in paths
        if path.is_file()
    ]
    if not frames:
        raise FileNotFoundError(f"no label artifact under {directory}; the universe is undefined")
    return pl.concat(frames).unique()


def explain_column_gaps(
    frame: pl.DataFrame,
    *,
    columns: Sequence[str],
    entity: str | Sequence[str],
    session: str,
    expected: dict[str, dict[str, MissingExpectation]] | None = None,
) -> dict[str, pl.DataFrame]:
    """说明各列空值相对于该列已产出行的位置。

    ``coverage_against`` 检查阶段是否为某个键写入行。若阶段为每个键都写入一行，却将估计窗口中的
    特征值留空，那么行覆盖率仍然完整，交付产物中的该特征却缺失了面板的十分之一——键存在，只有
    值缺失。本函数对每列单独执行相同的位置检查：该列为空的键构成缺失集合，有值的键构成产出
    集合，再由 ``explain_missing`` 对差异分类。这样，已拟合特征的预热缺失与已拟合序列中段的缺口
    就会被识别为不同情形。

    应按列声明，结果才有用，因为同一产物中的各类特征损失的行并不相同：滚动模型允许预热期缺失，
    全市场序列允许其开始之前的时段缺失，而基于报价曲面的价差会缺少曲面没有报价的键。因此，
    ``expected`` 将列名映射到 ``explain_missing`` 接受的位置声明。未列出的列仍会测量；因没有任何
    声明，其所有空值都会计入剩余未解释部分。
    """
    entity_cols = [entity] if isinstance(entity, str) else list(entity)
    key_cols = [*entity_cols, session]
    declared = expected or {}
    summaries: list[pl.DataFrame] = []
    residuals: list[pl.DataFrame] = []
    per_column: list[dict[str, object]] = []
    for column in columns:
        produced = frame.filter(pl.col(column).is_not_null()).select(key_cols)
        missing = frame.filter(pl.col(column).is_null()).select(key_cols)
        per_column.append(
            {
                "column": column,
                "rows": frame.height,
                "n_null": missing.height,
                "coverage": (frame.height - missing.height) / frame.height
                if frame.height
                else None,
                "declared": column in declared,
            }
        )
        if missing.height == 0:
            continue
        parts = explain_missing(
            missing,
            produced,
            entity=entity_cols,
            session=session,
            expected=declared.get(column),
        )
        summaries.append(parts["summary"].with_columns(pl.lit(column).alias("column")))
        if parts["residual"].height:
            # explain_missing 已将未声明的位置包含在结果中：其预算默认为零，因此该位置的每个实体都超预算，
            # 相应键也已计入 residual。若再次添加这些键，就会把所有未解释空值重复计数。
            residuals.append(parts["residual"].with_columns(pl.lit(column).alias("column")))

    summary = (
        pl.concat(summaries).select("column", pl.exclude("column"))
        if summaries
        else pl.DataFrame(schema={"column": pl.String, "where": pl.String})
    )
    residual = (
        pl.concat(residuals, how="diagonal_relaxed")
        if residuals
        else pl.DataFrame(schema={"column": pl.String})
    )
    return {
        "per_column": pl.DataFrame(per_column),
        "summary": summary,
        "residual": residual,
    }


def render_column_gaps(gaps: dict[str, pl.DataFrame], *, max_rows: int = 60) -> None:
    """按签署说明所需的顺序打印 ``explain_column_gaps``。

    首先显示逐列覆盖率：覆盖率 100% 的列无需进一步查看，而覆盖率 55% 的列就是需要解释的重点。
    其次显示有缺失列的位置分类。最后用一个数报告剩余未解释部分，使签署说明聚焦于任何声明都
    无法解释的内容，而不是某个百分比。
    """
    per_column = gaps["per_column"]
    dense = per_column.filter(pl.col("n_null") == 0)
    print(f"{per_column.height} feature column(s), {dense.height} with a value at every key")
    with pl.Config(
        tbl_rows=max_rows, tbl_cols=5, tbl_width_chars=WIDE, tbl_hide_dataframe_shape=True
    ):
        print(per_column.filter(pl.col("n_null") > 0).sort("coverage"))

    summary = gaps["summary"]
    if summary.height:
        print("where each column's nulls sit, and what accounts for them:")
        with pl.Config(
            tbl_rows=max_rows,
            tbl_cols=10,
            fmt_str_lengths=44,
            tbl_width_chars=WIDE,
            tbl_hide_dataframe_shape=True,
        ):
            print(summary)

    residual = gaps["residual"]
    if residual.height:
        by_column = residual.group_by("column").len().sort("len", descending=True)
        print(f"residual to explain: {residual.height:,} value(s) no declaration accounts for")
        with pl.Config(tbl_rows=max_rows, tbl_hide_dataframe_shape=True):
            print(by_column)
    else:
        print("residual to explain: none - every null sits where a declaration puts it")


def render_cross_sectional_dispersion(report: dict, *, max_rows: int = 20) -> None:
    """打印 ``cross_sectional_dispersion`` 报告：先给结论，再列出异常项。

    先报告占比，因为这是读者据以采取行动的数字；随后列出退化时段，因为占比本身不能说明它们
    是否集中在样本的一端——样本开头连续出现三次可能是预热期，零散出现的三次则意味着其他情形。
    """
    s = report["summary"]
    per_session = report["per_session"]

    if not s["n_rankable_sessions"]:
        print(f"{s['value']}: no session carries more than one entity - nothing to rank")
        return

    share = s["share_degenerate"]
    print(
        f"{s['value']}: {s['n_degenerate']:,} of {s['n_rankable_sessions']:,} rankable "
        f"session(s) rank nothing ({share:.2%}), at eps={s['eps']:g}"
    )
    if s["n_sessions"] != s["n_rankable_sessions"]:
        skipped = s["n_sessions"] - s["n_rankable_sessions"]
        print(f"  {skipped:,} session(s) carry a single entity and are not counted either way")
    print(
        f"  cross-sectional std across rankable sessions: min {s['min_std']:.3e}, "
        f"median {s['median_std']:.3e}"
    )

    offenders = per_session.filter(pl.col("degenerate"))
    if offenders.height:
        print(f"  the {min(offenders.height, max_rows):,} shown of {offenders.height:,}:")
        with pl.Config(tbl_rows=max_rows, tbl_width_chars=WIDE, tbl_hide_dataframe_shape=True):
            print(offenders.head(max_rows))
    else:
        print("  every rankable session orders its cross-section")
