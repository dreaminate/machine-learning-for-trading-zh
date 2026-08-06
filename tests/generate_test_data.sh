#!/bin/bash
# 为 CI 重新生成全部测试数据（原始数据与中间产物）。
#
# 从 review 仓库根目录运行。前置条件：
# - ML4T_DATA_PATH 指向完整生产数据（默认：~/Dropbox/ml4t/data）
# - 工作仓库位于 ~/ml4t/third-edition
# - review 仓库位于 ~/ml4t/technical_review
#
# 用法：
#   cd ~/ml4t/technical_review
#   bash tests/generate_test_data.sh [TEST_DATA_DIR]

set -euo pipefail

TEST_DATA_DIR="${1:-$HOME/ml4t/test-data}"
WORKING_REPO="$HOME/ml4t/third-edition"
REVIEW_REPO="$HOME/ml4t/technical_review"

echo "=== ML4T Test Data Generator ==="
echo "Output:       $TEST_DATA_DIR"
echo "Working repo: $WORKING_REPO"
echo "Review repo:  $REVIEW_REPO"
echo ""

# 第 1 步：生成抽样后的原始数据
echo "=== Step 1: Generating subsampled data ==="
cd "$WORKING_REPO"
uv run python tests/create_test_data.py \
    --source "${ML4T_DATA_PATH:-$HOME/Dropbox/ml4t/data}" \
    --output "$TEST_DATA_DIR/data" \
    --clean
echo ""

# 第 2 步：把 third-edition 的最新 notebook 部署到 review 仓库
echo "=== Step 2: Deploying latest notebooks ==="
cd "$WORKING_REPO"
uv run python scripts/deploy_to_review.py --all
echo ""

# 第 3 步：生成中间产物（通过 Papermill 运行流水线 notebook）
echo "=== Step 3: Generating intermediates ==="
cd "$REVIEW_REPO"
ML4T_DATA_PATH="$TEST_DATA_DIR/data" \
MPLBACKEND=Agg \
PLOTLY_RENDERER=json \
uv run python tests/generate_intermediates.py \
    --output "$TEST_DATA_DIR/intermediates"
echo ""

# 汇总
echo "=== Done ==="
echo "Test data directory: $TEST_DATA_DIR"
du -sh "$TEST_DATA_DIR/data" "$TEST_DATA_DIR/intermediates" 2>/dev/null || true
echo ""
echo "Next steps:"
echo "  cd $TEST_DATA_DIR"
echo "  git add -A"
echo "  git commit -m 'update: regenerate test data'"
echo "  git push"
