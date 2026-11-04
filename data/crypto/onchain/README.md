<a id="on-chain--defi-metrics"></a>

# 链上数据与 DeFi 指标

第 4 章使用这些公共链上指标，说明如何评估可用于交易 alpha 的另类数据。数据来自两个
无需 API 密钥的数据源：

- **DefiLlama**：总锁仓价值（TVL）及分链 TVL，日频，可追溯数年；
- **CoinGecko**：币种日频价格与成交量，即简化 OHLCV，免费版最多回溯 365 天。

<a id="license--cost"></a>

## 许可与成本

- **DefiLlama**：公共 API，无需密钥，未公布限流。根据 https://defillama.com/docs/api，数据以 Open Database License（`ODbL-1.0`）发布；公开使用时需要注明 DefiLlama 为来源。
- **CoinGecko**：免费公共 API，历史窗口限制为 365 天，吞吐约每分钟 10-50 次请求。署名要求见 https://www.coingecko.com/en/api/terms。

默认下载结果低于 5 MB，包括 1 个总 TVL、4 个分链 TVL 和 1 个 ETH OHLCV 文件；
运行时间少于 1 分钟。

<a id="download"></a>

## 下载

```bash
# 默认：总 TVL、4 条主要公链的 TVL 与 ETH 价格
uv run python data/crypto/onchain/download.py

# 仅下载 DefiLlama 的总 TVL 与分链 TVL
uv run python data/crypto/onchain/download.py --dataset defillama

# 仅下载 ETH 价格
uv run python data/crypto/onchain/download.py --dataset coingecko

# 自定义公链列表
uv run python data/crypto/onchain/download.py --chains Ethereum,Solana,Arbitrum

# 其他币种（CoinGecko id，小写）
uv run python data/crypto/onchain/download.py --dataset coingecko --coins bitcoin
```

`$ML4T_DATA_PATH/crypto/onchain/` 下的输出：

| 文件 | 来源 | 内容 |
| --- | --- | --- |
| `defillama_tvl_total.parquet` | DefiLlama | 全链总 TVL |
| `defillama_tvl_<chain>.parquet` | DefiLlama | 单链 TVL（例如 `ethereum`, `solana`） |
| `coingecko_<coin>.parquet` | CoinGecko | 日频 `price_usd`, `volume_usd`（365 天窗口） |

所有文件采用统一数据结构：`timestamp`（Date）以及一至两个数值列。

<a id="loading"></a>

## 加载

```python
from data import load_defillama_chain_tvl, load_coingecko_ohlcv

total_tvl = load_defillama_chain_tvl()                # 全链总 TVL
eth_tvl   = load_defillama_chain_tvl("Ethereum")
eth_px    = load_coingecko_ohlcv()                    # 默认加载 ETH
btc_px    = load_coingecko_ohlcv("bitcoin")
```

如果请求的 parquet 缺失，加载函数会抛出 `DataNotFoundError`，并给出对应的生成命令，
其中包含正确的 `--chains` 或 `--coins` 参数。

<a id="rate-limits"></a>

## 请求限流

- **DefiLlama**：未公布请求上限；本脚本串行下载，不额外等待；
- **CoinGecko**：免费版约每分钟 10-50 次请求。脚本默认在不同币种之间等待 2 秒，足以覆盖第 4 章使用的少量币种。如需更多请求额度，应使用额度更高的付费方案或提供 demo API 密钥。

<a id="consumers"></a>

## 使用方

- 第 4 章 NB 09：`09_onchain_fundamentals.py`；
- 第 4 章 NB 11：`11_defi_tvl_evaluation.py`，数据评估案例。
