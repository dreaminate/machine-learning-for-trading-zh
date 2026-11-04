#!/usr/bin/env bash
# 重新生成 ml4t/third-edition-test-data 中的 CI 测试夹具集。
#
# 从本仓库根目录（~/ml4t/public）运行。三个步骤可以分开，每步均可单独重跑；
# 通常不需要执行完整流程。常见触发原因是某个数据集未通过 schema 检查，
# 此时在步骤 1 中使用 --dataset，再对受影响的案例研究执行步骤 2 即可。
#
#   步骤 1  create_test_data.py          对生产数据抽取子样本 -> data/
#   步骤 2  generate_intermediates.py    运行流水线各阶段     -> intermediates/
#   步骤 3  sample_registry_for_tests.py 将生产注册表的行复制到
#                                        intermediates/<cs>/run_log/registry.db
#
# 步骤 3 不可省略；本脚本和 test-data README 曾都遗漏了它。有些后期阶段
# 笔记本（us_firm_characteristics/08a_ipca 和 08_latent_factors，以及各案例研究的
# model_analysis 和 strategy_analysis 阶段）只支持重放：它们拒绝拟合，
# 只读取已注册结果。若没有步骤 3，缓存未命中会导致失败，看起来像代码缺陷，
# 而不是测试夹具缺失。
#
# 本脚本的旧版本引用了均不存在的 ~/ml4t/third-edition 和 ~/ml4t/technical_review，
# 并调用同样不存在的 scripts/deploy_to_review.py。生成器现在位于公开仓库，
# 没有单独的审阅仓库可供部署。
#
# 生产数据根目录原为 ~/ml4t/code/data，直到该仓库于 2026-09-02 被删除。
# 现在使用 ~/Dropbox/ml4t/data：它是只读输入，可从供应商文件复现。
# 它不是本仓库中约 47 MB 的 data/ 骨架目录，后者包含加载器，不包含完整数据集。
#
# 用法：
#   bash tests/generate_test_data.sh [TEST_DATA_DIR]
#
# 环境变量：
#   ML4T_SOURCE_DATA   要抽取子样本的生产数据根目录（默认 ~/Dropbox/ml4t/data）
#   STEPS              1,2,3 中以逗号分隔的子集（默认全部）
#   CASE_STUDIES       步骤 2 使用的空格分隔名单（默认全部九个）
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DATA_DIR="${1:-$HOME/ml4t/test-data}"
SOURCE_DATA="${ML4T_SOURCE_DATA:-$HOME/Dropbox/ml4t/data}"
STEPS="${STEPS:-1,2,3}"

# 只有步骤 1 读取生产数据；步骤 2 和 3 使用测试夹具集与案例研究注册表，
# 因此若始终要求生产数据存在，就会阻碍常见的单步骤重跑。
if [[ ",$STEPS," == *",1,"* && ! -d "$SOURCE_DATA" ]]; then
  echo "ERROR: production data root not found: $SOURCE_DATA" >&2
  echo "Set ML4T_SOURCE_DATA to the directory holding the full datasets." >&2
  exit 1
fi

echo "=== ML4T test-data regeneration ==="
echo "Repo:        $REPO_ROOT"
echo "Source data: $SOURCE_DATA"
echo "Output:      $TEST_DATA_DIR"
echo "Steps:       $STEPS"
echo ""

cd "$REPO_ROOT"

# 无界面执行需要 MPLBACKEND=Agg。
#
# 此处不导出 PLOTLY_RENDERER，但这并不表示该变量未被设置：步骤 2 通过
# run_notebook() 运行笔记本，该函数会自行设置 PLOTLY_RENDERER=json。
# 本脚本中这样做是安全的，因为它只写入 parquet 中间产物；执行后的笔记本
# 保存为 git 忽略的 _executed_*.ipynb，随后被丢弃。JSON 渲染器所违反的规则
# 适用于重新执行已提交的笔记本：它输出 JSON 块而非 image/png，使图表在
# GitHub 上显示为原始 JSON。绝不能用本脚本的步骤 2 更新已提交的笔记本。
export MPLBACKEND=Agg

if [[ ",$STEPS," == *",1,"* ]]; then
  echo "=== Step 1: subsample raw data ==="
  # 使用 --clean，使重建后不残留当前规格不再生成的文件。无论是否使用此参数，
  # 清单都会根据规格重写，因此若不清理，已停用或重命名的产物会失去清单条目，
  # 却仍留在磁盘上，下方的 "git add -A" 又会将其提交回测试夹具集。
  uv run python tests/create_test_data.py \
      --source "$SOURCE_DATA" \
      --output "$TEST_DATA_DIR/data" \
      --clean
  echo ""
fi

if [[ ",$STEPS," == *",2,"* ]]; then
  echo "=== Step 2: generate pipeline intermediates ==="
  cs_args=()
  if [[ -n "${CASE_STUDIES:-}" ]]; then
    # shellcheck disable=SC2206
    cs_args=(--case-studies ${CASE_STUDIES})
  fi
  ML4T_DATA_PATH="$TEST_DATA_DIR/data" \
  uv run python tests/generate_intermediates.py \
      --output "$TEST_DATA_DIR/intermediates" \
      "${cs_args[@]}"
  echo ""
fi

if [[ ",$STEPS," == *",3,"* ]]; then
  echo "=== Step 3: sample production registries ==="
  # 读取各案例研究的生产 run_log/registry.db，并复制其中的子集。
  # 对生产注册表只读，绝不写入。
  uv run python tests/sample_registry_for_tests.py \
      --output "$TEST_DATA_DIR/intermediates"
  echo ""
fi

echo "=== Done ==="
du -sh "$TEST_DATA_DIR/data" "$TEST_DATA_DIR/intermediates" 2>/dev/null || true
echo ""
echo "Review and commit in the test-data repo:"
echo "  cd $TEST_DATA_DIR && git status && git add -A && git commit"
