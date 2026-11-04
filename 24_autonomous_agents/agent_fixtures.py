"""预测智能体实践部分使用的预测市场问题夹具。

两种来源：
- **实时问题**（默认）：从 Polymarket 的 Gamma API 获取，问题确实尚未解决，因此 LLM 无法从训练数据
  中直接找到答案。
- **评估面板**（静态）：包含 10 个结果已知的问题，用于演示评分方法（NB09）。

API 不可用时（例如离线、CI 或被限流），实时问题函数会回退到静态演示问题。
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime
from pathlib import Path

from agent_schemas import ForecastQuestion

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 评估面板：10 个已有结果的二元问题
# ---------------------------------------------------------------------------

RESOLVED_QUESTIONS: list[ForecastQuestion] = [
    # --- 美国宏观经济 ---
    ForecastQuestion(
        question="Will the Federal Reserve cut rates at the March 2025 FOMC meeting?",
        description="Cut = any reduction in the federal funds target rate at the March 18-19, 2025 meeting.",
        resolution_date="2025-03-19",
        cutoff_date="2025-03-10",
        current_market_price=0.04,
        resolved_outcome=0.0,  # 美联储维持利率不变
    ),
    ForecastQuestion(
        question="Will US CPI year-over-year for January 2025 come in at or above 3.0%?",
        description="Based on BLS CPI release for January 2025. YoY headline CPI >= 3.0% resolves YES.",
        resolution_date="2025-02-12",
        cutoff_date="2025-02-05",
        current_market_price=0.55,
        resolved_outcome=1.0,  # CPI 为 3.0%；达到或超过 3.0% 时判定为 YES
    ),
    # --- 科技公司财报 ---
    ForecastQuestion(
        question="Will NVIDIA beat Q4 FY2025 earnings expectations?",
        description="NVIDIA reports Q4 FY2025 on Feb 26, 2025. Beat = revenue AND EPS above consensus estimates.",
        resolution_date="2025-02-26",
        cutoff_date="2025-02-20",
        current_market_price=0.68,
        resolved_outcome=1.0,  # NVIDIA 的营收和每股收益均超过预期
    ),
    ForecastQuestion(
        question="Will TSLA report Q4 2024 deliveries above 500,000 vehicles?",
        description="Tesla Q4 2024 delivery numbers announced Jan 2, 2025. Resolves YES if total deliveries > 500K.",
        resolution_date="2025-01-02",
        cutoff_date="2024-12-28",
        current_market_price=0.62,
        resolved_outcome=0.0,  # Tesla 交付 495,000 辆，低于 500,000 辆的门槛
    ),
    # --- 市场 ---
    ForecastQuestion(
        question="Will the S&P 500 close above 6,000 on January 31, 2025?",
        description="Based on the S&P 500 index closing value on Jan 31, 2025.",
        resolution_date="2025-01-31",
        cutoff_date="2025-01-25",
        current_market_price=0.45,
        resolved_outcome=1.0,  # 1 月 31 日收盘：6,040.53
    ),
    ForecastQuestion(
        question="Will a major tech IPO (>$1B valuation) price in Q1 2025?",
        description="A technology company must complete its IPO on a US exchange with initial valuation above $1B by March 31, 2025.",
        resolution_date="2025-03-31",
        cutoff_date="2025-03-15",
        current_market_price=0.30,
        resolved_outcome=1.0,  # CoreWeave 于 3 月 27 日定价，并在 3 月完成 IPO
    ),
    # --- 加密资产 ---
    ForecastQuestion(
        question="Will Bitcoin exceed $100,000 before March 1, 2025?",
        description="BTC/USD must trade above $100,000 on any major exchange before March 1, 2025 UTC.",
        resolution_date="2025-03-01",
        cutoff_date="2025-02-20",
        current_market_price=0.42,
        resolved_outcome=1.0,  # 2024 年 12 月已超过 100,000 美元
    ),
    # --- 地缘政治 ---
    ForecastQuestion(
        question="Will the US impose new tariffs on Chinese goods before April 2025?",
        description="New tariff actions (executive order, proclamation, or trade measure) targeting Chinese imports announced before April 1, 2025.",
        resolution_date="2025-04-01",
        cutoff_date="2025-03-20",
        current_market_price=0.75,
        resolved_outcome=1.0,  # Trump 于 2025 年 2 月加征关税
    ),
    # --- 科技 ---
    ForecastQuestion(
        question="Will OpenAI release GPT-5 before April 2025?",
        description="Official release (not preview/beta) of a model explicitly named GPT-5 by OpenAI before April 1, 2025.",
        resolution_date="2025-04-01",
        cutoff_date="2025-03-20",
        current_market_price=0.15,
        resolved_outcome=0.0,  # 截至 2025 年 4 月尚未发布 GPT-5
    ),
    # --- 公司 ---
    ForecastQuestion(
        question="Will Apple announce a foldable device at its Spring 2025 event?",
        description="Apple officially announces (not rumor) a foldable iPhone, iPad, or Mac at any event before July 2025.",
        resolution_date="2025-06-30",
        cutoff_date="2025-03-15",
        current_market_price=0.08,
        resolved_outcome=0.0,  # 未发布折叠设备
    ),
]


def get_evaluation_panel() -> list[ForecastQuestion]:
    """返回已恢复结果来源的教学问题。"""
    audit_path = Path(__file__).resolve().parent / "forecast_traces/evaluation_panel_recovery.json"
    audit = json.loads(audit_path.read_text())
    for question, record in zip(RESOLVED_QUESTIONS, audit["records"], strict=True):
        if question.question != record["question"]:
            raise ValueError("Outcome recovery no longer matches the teaching panel")
        question.outcome_sources = record["outcome_sources"]
        question.outcome_note = record["outcome_note"]
        question.known_before_cutoff = record["known_before_cutoff"]
        question.market_price_provenance = record["market_price_provenance"]
    return list(RESOLVED_QUESTIONS)


def get_demo_question() -> ForecastQuestion:
    """为 NB01–NB04 教学 Notebook 返回一个演示问题。

    使用 NVIDIA 财报问题——这是一个结果明确且广为人知的事件。
    """
    return RESOLVED_QUESTIONS[2]  # NVIDIA 2025 财年第四季度财报


def get_demo_questions(n: int = 3) -> list[ForecastQuestion]:
    """为流水线演示返回 n 个问题。"""
    return RESOLVED_QUESTIONS[:n]


# ---------------------------------------------------------------------------
# 固定的本章问题（在预测章节各部分之间统一使用）
# ---------------------------------------------------------------------------
#
# 预测 Notebook 会使用两个*固定*问题之一进行预测，使本章保持连贯的叙事，而非受每个 Notebook 上次运行时
# 恰好热门的市场问题影响。两个问题都来自真实且当前尚未解决的预测市场；下方价格是 2026-06-09 捕获的
# 快照。预测市场预测具有时点性：重新运行会获取新的网页证据并产生不同数值；市场问题一旦解决，就应替换
# 为相同类型的当前问题。
#
#   CHAPTER_CLEAR_QUESTION      — 一个宏观问题，其公开证据都指向同一方向，财经媒体的报道也广泛且一致。
#       NB06 使用它展示独立智能体会得出相似预测（NB08 也会在完整流水线中再次运行）：即使搜索路径
#       不同，只要证据指向同一方向，最终预测仍会接近。
#   CHAPTER_CONTESTED_QUESTION  — 一个有可信证据分别支持两种结论的问题。NB04、NB07、NB08 和 NB10
#       使用它展示更大的预测差异，从而让对抗辩论和监督者协调有内容可处理。
#
# 这种对比本身就是要点：预测分散程度取决于问题证据存在多少争议，而非温度设置。NB09 则有意使用另一组
# 结果已经*解决*的问题，因为校准评分需要已知结果。

CHAPTER_CLEAR_QUESTION = ForecastQuestion(
    question="Will the US enter a recession by the end of 2026?",
    description=(
        "Resolves YES if US real GDP (seasonally adjusted annualized) contracts "
        "for two consecutive quarters between Q2 2025 and Q4 2026, or the NBER "
        "declares a recession dated within that window."
    ),
    resolution_date="2027-01-31",
    cutoff_date="",
    current_market_price=0.175,
    resolved_outcome=None,
)

CHAPTER_CONTESTED_QUESTION = ForecastQuestion(
    question="Will the Federal Reserve hike rates in 2026?",
    description=(
        "Resolves YES if the upper bound of the federal funds target rate is "
        "increased at any point between January 1, 2026 and the Fed's December "
        "2026 meeting (scheduled December 8-9, 2026)."
    ),
    resolution_date="2026-12-09",
    cutoff_date="",
    current_market_price=0.545,
    resolved_outcome=None,
)


def get_chapter_clear_question() -> ForecastQuestion:
    """返回固定的单向证据问题（NB06 意见一致演示）。

    公开证据指向同一方向，因此独立研究智能体会得出相似预测，展示“差异来自问题，而非温度”的结论。
    参阅模块中关于固定章节问题的说明。
    """
    return CHAPTER_CLEAR_QUESTION


def get_chapter_contested_question() -> ForecastQuestion:
    """返回固定的争议问题（NB04、NB07、NB08、NB10）。

    可信证据分别指向两种结论，因此智能体预测会分散；辩论和监督者机制正是为协调这种分歧而设计。
    参阅模块中关于固定章节问题的说明。
    """
    return CHAPTER_CONTESTED_QUESTION


# ---------------------------------------------------------------------------
# 从 Polymarket 获取实时问题（Gamma API）
# ---------------------------------------------------------------------------

_GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"

# 财经/经济标签——确保问题与本书主题相关，并避免政治争议或网络迷因内容。
_FINANCIAL_TAGS = ("finance", "economy", "stocks", "crypto", "fed")


def _parse_market_price(market: dict) -> float | None:
    """从市场字典中提取 p(YES)，并处理 JSON 字符串字段。"""
    outcomes = market.get("outcomes", "[]")
    prices = market.get("outcomePrices", "[]")
    if isinstance(outcomes, str):
        try:
            outcomes = json.loads(outcomes)
        except (json.JSONDecodeError, TypeError):
            return None
    if isinstance(prices, str):
        try:
            prices = json.loads(prices)
        except (json.JSONDecodeError, TypeError):
            return None

    if not isinstance(outcomes, list) or len(outcomes) != 2:
        return None
    if not isinstance(prices, list) or len(prices) != 2:
        return None

    names = [str(o).strip().lower() for o in outcomes]
    if "yes" not in names:
        return None

    try:
        return float(prices[names.index("yes")])
    except (ValueError, TypeError, IndexError):
        return None


def _fetch_polymarket_markets(n: int = 10) -> list[tuple[dict, float]]:
    """从 Polymarket Gamma API 获取开放的二元财经市场。

    使用 ``/events`` 端点，并按财经标签别名（finance、economy、stocks、crypto、fed）筛选，
    确保结果与本书主题相关。

    返回按交易量排序的 (market_dict, p_yes) 元组列表；API 不可用时返回空列表。
    """
    try:
        import httpx
    except ImportError:
        log.debug("httpx not installed — skipping Polymarket fetch")
        return []

    # 收集所有财经标签下的市场，并按市场 ID 去重
    seen: set[str] = set()
    candidates: list[tuple[dict, float]] = []

    for tag in _FINANCIAL_TAGS:
        try:
            resp = httpx.get(
                _GAMMA_EVENTS_URL,
                params={"closed": "false", "tag_slug": tag, "limit": 15},
                timeout=10,
            )
            resp.raise_for_status()
            events = resp.json()
        except Exception as exc:
            log.debug("Polymarket API error (tag=%s): %s", tag, exc)
            continue

        for event in events:
            for m in event.get("markets", []):
                if m.get("closed"):
                    continue
                mid = str(m.get("id", ""))
                if mid in seen:
                    continue
                seen.add(mid)

                p_yes = _parse_market_price(m)
                if p_yes is None:
                    continue
                # 跳过接近结算的市场（仅保留 8%–92% 概率区间）
                if p_yes > 0.92 or p_yes < 0.08:
                    continue

                candidates.append((m, p_yes))

    candidates.sort(key=lambda x: float(x[0].get("volume", 0) or 0), reverse=True)
    return candidates[:n]


def _sanitize_for_prompt(text: str, max_len: int) -> str:
    """移除控制字符并限制长度，以便安全地插入 LLM 提示词。"""
    cleaned = "".join(ch for ch in text if ch == "\n" or ch == "\t" or ord(ch) >= 0x20)
    return cleaned[:max_len]


def _market_to_question(market: dict, p_yes: float) -> ForecastQuestion:
    """将 Polymarket 市场字典转换为 ForecastQuestion。

    标题和描述在插入 LLM 提示词之前会先进行净化（移除控制字符并限制长度），以降低攻击者利用市场元数据
    注入提示词的风险。
    """
    raw_title = str(market.get("question") or market.get("title") or "")
    raw_description = market.get("description") or ""
    title = _sanitize_for_prompt(raw_title, max_len=300)
    description = _sanitize_for_prompt(raw_description, max_len=500)
    end_date = str(market.get("endDate") or "")
    end_date = end_date[:10] if len(end_date) >= 10 else ""  # YYYY-MM-DD 格式

    return ForecastQuestion(
        question=title,
        description=description,
        resolution_date=end_date,
        cutoff_date="",
        current_market_price=round(p_yes, 3),
        resolved_outcome=None,
    )


def get_live_question(source: str = "polymarket") -> ForecastQuestion:
    """获取一个实时预测市场问题。

    API 不可用时回退到 get_demo_question()。
    """
    if source != "polymarket":
        raise ValueError(f"Unsupported source: {source!r}; only 'polymarket' is implemented")
    markets = _fetch_polymarket_markets(n=1)
    if markets:
        return _market_to_question(*markets[0])
    log.info("Polymarket unavailable — falling back to static demo question")
    return get_demo_question()


def get_live_questions(n: int = 3, source: str = "polymarket") -> list[ForecastQuestion]:
    """获取 n 个实时预测市场问题。

    API 不可用时回退到 get_demo_questions(n)。
    """
    if source != "polymarket":
        raise ValueError(f"Unsupported source: {source!r}; only 'polymarket' is implemented")
    markets = _fetch_polymarket_markets(n=n)
    if markets:
        return [_market_to_question(m, p) for m, p in markets]
    log.info("Polymarket unavailable — falling back to %d static demo questions", n)
    return get_demo_questions(n)


# ---------------------------------------------------------------------------
# 从 Kalshi 获取实时问题（Trade API v2）
# ---------------------------------------------------------------------------

_KALSHI_MARKET_URL = "https://api.elections.kalshi.com/trade-api/v2/markets"


def _kalshi_field_float(market: dict, *names: str) -> float | None:
    """兼容不同模式版本，解析 Kalshi 的 *_dollars 或数值字段。"""
    for name in names:
        v = market.get(name)
        if v in (None, ""):
            continue
        try:
            return float(v)
        except (ValueError, TypeError):
            continue
    return None


def _kalshi_market_to_question(market: dict) -> ForecastQuestion:
    """将 Kalshi 市场字典转换为 ForecastQuestion。

    概率取自 ``last_price_dollars``（最近成交价）；若没有最近成交价，则使用
    ``yes_bid_dollars`` / ``yes_ask_dollars`` 的中间值。
    """
    last = _kalshi_field_float(market, "last_price_dollars")
    bid = _kalshi_field_float(market, "yes_bid_dollars")
    ask = _kalshi_field_float(market, "yes_ask_dollars")
    if last is not None and last > 0:
        p_yes = last
    elif bid is not None and ask is not None:
        p_yes = (bid + ask) / 2
    elif bid is not None:
        p_yes = bid
    else:
        raise RuntimeError(f"Kalshi market {market.get('ticker')!r} has no price data")

    raw_title = str(market.get("title") or market.get("ticker") or "")
    raw_subtitle = str(market.get("yes_sub_title") or market.get("subtitle") or "")
    raw_rules = str(market.get("rules_primary") or "")
    title = _sanitize_for_prompt(raw_title, max_len=300)
    description = _sanitize_for_prompt(f"{raw_subtitle}. {raw_rules}".strip(". "), max_len=500)
    close = str(market.get("close_time") or "")
    resolution_date = close[:10] if len(close) >= 10 else ""

    return ForecastQuestion(
        question=title,
        description=description,
        resolution_date=resolution_date,
        cutoff_date="",
        current_market_price=round(p_yes, 3),
        resolved_outcome=None,
    )


# 美联储政策静态替代问题。当固定股票代码和事件系列搜索都失败时（例如 Kalshi 服务中断、模式变更，或
# 所有 FEDHIKE 市场同时结算），会使用该问题作为最后回退。它与本章叙事锚点一致，确保 §24.7 的争议
# 问题仍有连贯的问题可供使用。
_FED_FALLBACK_QUESTION = ForecastQuestion(
    question="Will the Federal Reserve hike rates in the next 12 months?",
    description=(
        "Contested macro forecast on near-term Fed policy. Static stand-in "
        "used when no live Kalshi FEDHIKE market resolves; the agent runs "
        "against this question with no live market price."
    ),
    resolution_date="",
    cutoff_date="",
    current_market_price=None,
    resolved_outcome=None,
)


def _find_active_event_market(
    event_ticker: str,
    *,
    price_min: float = 0.20,
    price_max: float = 0.80,
    min_days_to_close: int = 180,
) -> dict | None:
    """返回 Kalshi 事件系列中交易量最大的活跃市场。

    筛选条件：status=active、最近成交价在 ``[price_min, price_max]`` 内（仍有争议），且
    close_time 至少在 ``min_days_to_close`` 天之后。返回交易量最大的匹配项。若没有符合条件的市场，
    或 API 不可用，则返回 ``None``。
    """
    try:
        import httpx
    except ImportError:
        return None

    try:
        resp = httpx.get(
            _KALSHI_MARKET_URL,
            params={"event_ticker": event_ticker, "status": "open", "limit": 50},
            timeout=10,
        )
        resp.raise_for_status()
        markets = resp.json().get("markets", []) or []
    except Exception as exc:
        log.debug("Kalshi event-series search failed for %s: %s", event_ticker, exc)
        return None

    today = datetime.now(UTC).date()
    candidates: list[tuple[float, dict]] = []
    for m in markets:
        if m.get("status") != "active":
            continue
        price = _kalshi_field_float(m, "last_price_dollars")
        if price is None or not (price_min <= price <= price_max):
            continue
        close = str(m.get("close_time") or "")[:10]
        try:
            close_date = date.fromisoformat(close)
        except ValueError:
            continue
        if (close_date - today).days < min_days_to_close:
            continue
        volume = float(m.get("volume", 0) or 0)
        candidates.append((volume, m))

    if not candidates:
        return None
    candidates.sort(key=lambda v: v[0], reverse=True)
    return candidates[0][1]


def get_kalshi_question(ticker: str) -> ForecastQuestion:
    """根据股票代码获取 Kalshi 市场；固定市场结算后会滚动到后续周期。

    NB06 使用此函数将多智能体演示固定到一个不确定性较高的宏观问题。回退顺序如下：

    1. 尝试固定股票代码。如果市场仍有效，且捕获概率仍处于争议区间，则返回该市场。
    2. 若固定股票代码不可用（404 或市场已结算），则在同一事件系列中搜索（取首个 ``-`` 之前的前缀），
       找到争议区间内、结算日期足够靠后且交易量最大的活跃市场。这样可滚动到后续周期——当
       ``FEDHIKE-26DEC31`` 结算后，搜索会找到 ``FEDHIKE-27DEC31``，本章叙事仍可继续。
    3. 若以上均失败，则返回美联储政策静态替代问题，使 Kalshi 无法访问时 Notebook 仍能完成。
    """
    try:
        import httpx
    except ImportError as exc:
        raise RuntimeError("httpx is required for Kalshi fetch") from exc

    # 步骤 1：尝试固定股票代码
    try:
        resp = httpx.get(f"{_KALSHI_MARKET_URL}/{ticker}", timeout=10)
        if resp.status_code == 200:
            market = resp.json().get("market")
            if market and market.get("status") == "active":
                return _kalshi_market_to_question(market)
            log.info("Kalshi market %s is no longer active — searching event series", ticker)
        else:
            log.info(
                "Kalshi ticker %s returned %d — searching event series", ticker, resp.status_code
            )
    except Exception as exc:
        log.info("Kalshi unavailable for %s (%s) — searching event series", ticker, exc)

    # 步骤 2：在同一事件系列内滚动到后续周期
    event_ticker = ticker.split("-", 1)[0]
    fallback = _find_active_event_market(event_ticker)
    if fallback is not None:
        log.info(
            "Kalshi event-series roll-forward: %s → %s (close=%s)",
            ticker,
            fallback.get("ticker"),
            str(fallback.get("close_time", ""))[:10],
        )
        return _kalshi_market_to_question(fallback)

    # 步骤 3：使用美联储政策静态替代问题
    log.info(
        "Kalshi event series %s has no qualifying active market — using static Fed stand-in",
        event_ticker,
    )
    return _FED_FALLBACK_QUESTION
