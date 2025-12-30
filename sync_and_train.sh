#!/bin/bash
# ============================================================
# 远程服务器同步和训练脚本
# ============================================================

# 配置 - 请修改为你的服务器信息
REMOTE_USER="your_username"
REMOTE_HOST="your_server_ip"
REMOTE_DIR="/path/to/remote/robot_cc"
LOCAL_DIR="/Users/new_boy/Desktop/robot_cc"

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  机械臂抓取模型 - 远程同步脚本${NC}"
echo -e "${GREEN}========================================${NC}"

# 需要同步的文件列表
FILES_TO_SYNC=(
    "src/dataset_v2.py"
    "src/model_v2.py"
    "train_v2.py"
    "evaluate_v2.py"
    "configs/config_v2.yaml"
    "requirements.txt"
)

# 1. 同步文件到远程服务器
sync_files() {
    echo -e "\n${YELLOW}[1/3] 同步文件到远程服务器...${NC}"

    for file in "${FILES_TO_SYNC[@]}"; do
        echo "  同步: $file"
        rsync -avz --progress "$LOCAL_DIR/$file" "$REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR/$file"
    done

    echo -e "${GREEN}✓ 文件同步完成${NC}"
}

# 2. 在远程服务器上安装依赖
install_deps() {
    echo -e "\n${YELLOW}[2/3] 安装依赖...${NC}"

    ssh "$REMOTE_USER@$REMOTE_HOST" << 'EOF'
        cd $REMOTE_DIR
        pip install -r requirements.txt
        pip install peft  # LoRA 支持
EOF

    echo -e "${GREEN}✓ 依赖安装完成${NC}"
}

# 3. 开始训练
start_training() {
    echo -e "\n${YELLOW}[3/3] 开始训练...${NC}"

    ssh "$REMOTE_USER@$REMOTE_HOST" << EOF
        cd $REMOTE_DIR

        # 使用 nohup 后台运行，防止 SSH 断开导致训练中断
        nohup python train_v2.py \
            --config configs/config_v2.yaml \
            --data_root ./data/train_4 \
            > logs/training_v2.log 2>&1 &

        echo "训练已在后台启动，PID: \$!"
        echo "查看日志: tail -f logs/training_v2.log"
EOF

    echo -e "${GREEN}✓ 训练已启动${NC}"
}

# 主菜单
main() {
    echo ""
    echo "请选择操作:"
    echo "  1) 同步文件"
    echo "  2) 安装依赖"
    echo "  3) 开始训练"
    echo "  4) 全部执行 (同步 + 安装 + 训练)"
    echo "  5) 退出"
    echo ""
    read -p "请输入选项 [1-5]: " choice

    case $choice in
        1) sync_files ;;
        2) install_deps ;;
        3) start_training ;;
        4)
            sync_files
            install_deps
            start_training
            ;;
        5) exit 0 ;;
        *) echo -e "${RED}无效选项${NC}" ;;
    esac
}

# 运行
main
