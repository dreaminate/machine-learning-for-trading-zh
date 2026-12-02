import ast
from pathlib import Path

import polars as pl
from rapidfuzz import fuzz as rfuzz
from rapidfuzz import process as rprocess

NOTEBOOK = (
    Path(__file__).resolve().parents[1] / "04_fundamental_alternative_data/05_entity_resolution.py"
)
DEFINITIONS = {
    "LEGAL_SUFFIXES",
    "normalize_company_name",
    "fuzzy_match",
    "SecurityMaster",
    "FUZZY_THRESHOLD",
}


def _build_master():
    """执行 Notebook 的解析器定义和证券主表单元。

    从 `master = SecurityMaster()` 开始，执行所有顶层语句，直到 `master.entities` 的展示位置，因而读取的是 Notebook 实际登记的别名。
    """
    module = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    nodes, in_master = [], False
    for node in module.body:
        name = getattr(node, "name", None) or getattr(
            getattr(node, "targets", [None])[0], "id", None
        )
        if name in DEFINITIONS:
            nodes.append(node)
        if name == "master":
            in_master = True
        if in_master:
            if isinstance(node, ast.Expr) and ast.unparse(node) == "master.entities":
                break
            nodes.append(node)
    ns = {"pl": pl, "rfuzz": rfuzz, "rprocess": rprocess}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), ns)
    return ns["master"]


def test_class_c_ticker_resolves_to_its_own_security():
    """GOOG（C 类）和 GOOGL（A 类）是同一发行人的两只证券。

    把 GOOG 列作 GOOGL 的别名，会在别名阶段返回 GOOGL。若 GOOG 没有独立记录，模糊匹配也会因为 “goog” 和 “googl” 的得分高于阈值而返回 GOOGL。两种做法都会在连接数据时将价格和股数不同的证券合并。
    """
    master = _build_master()
    assert master.resolve("GOOG")["ticker"] == "GOOG"


def test_class_a_ticker_and_brand_still_resolve_to_class_a():
    """对照：A 类代码及 Alphabet 的曾用名仍解析为 GOOGL。"""
    master = _build_master()
    assert master.resolve("GOOGL")["ticker"] == "GOOGL"
    assert master.resolve("Google LLC")["ticker"] == "GOOGL"
