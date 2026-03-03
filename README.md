# Battlefield-Planner-PureDQN

这是一个**纯 DQN** 的战场路径规划项目：
- 训练时使用 `epsilon-greedy` 探索；
- 评估/可视化时使用 `greedy`（`epsilon=0`）；
- 推理阶段不依赖额外规则兜底（不做外部 A*、不做阈值触发式逃逸器）。

当前版本重点强化了“打转/局部震荡”问题：
- 状态加入短时历史与局部足迹热力图；
- 奖励函数加入重复访问与长期无进展惩罚。

---

## 1. 项目结构与模块设计

### 1.1 核心目录
- `core/physics.py`：扇形侦测概率模型（几何+分层探测区）。
- `core/environment.py`：网格环境、动作定义、奖励计算、历史记忆（访问热度/回环信号）。
- `logic/dqn_agent.py`：Dueling DQN + Double DQN 目标计算 + 经验回放。
- `scripts_ml/tkinter_renderer.py`：Tkinter 可视化渲染。

### 1.2 入口脚本
- `entry_dqn.py`：训练入口（多场景轮训 + 周期验证 + 最优模型保存）。
- `evaluate_dqn_batch.py`：常规验证集批量评估。
- `evaluate_single_sector_batch.py`：单扇形专项评估（含震荡统计）。
- `visualize_dqn_path.py`：单场景轨迹可视化。

### 1.3 配置目录
- `config/train_scenarios`：训练场景集。
- `config/val_scenarios`：验证场景集。
- `config/single_sector_scenarios`：单扇形测试场景集。

---

## 2. 环境建模（Environment）

### 2.1 状态与动作
- 网格大小：`grid_size x grid_size`。
- 起点：`start_pos`，终点：`goal_pos`。
- 动作空间：8 连通移动（上下左右 + 4 个对角）。

### 2.2 敌人侦测概率（`core/physics.py`）
每个敌人由以下参数描述：
- `pos`：敌人位置；
- `theta`：扇形朝向角；
- `alpha`：扇形开角；
- `detection_zones`：分层半径概率区（例如 `[{"r":4,"p":0.85}]`）。

在目标点处的发现概率由“几何方位 + 距离 + 分层区间”共同决定；多敌人融合时采用独立未发现概率相乘：

$$
P_{combined}=1-\prod_i(1-P_i)
$$

---

## 3. 纯 DQN 状态特征设计

当前 `STATE_DIM = 50`，由两部分组成：

### 3.1 基础特征（25 维）
- 自身归一化位置（2）
- 指向目标的相对位移（2）
- 当前点风险：`combined` 与 `max`（2）
- 8 个候选下一步位置的 `combined risk`（8）
- 上一步位移（2）
- 连续原地计数（1）
- 上一步动作 one-hot（8）

### 3.2 局部足迹热力图（25 维）
- 以当前位置为中心，提取 `5x5` 邻域访问次数；
- 使用 `log1p` + 全局峰值归一化；
- 展平后拼接到状态向量。

作用：让网络“看见”自己是否在重复踩同一片区域，从而学习规避环路。

---

## 4. 奖励函数设计（重点）

奖励位于 `core/environment.py::step()`，核心项如下。

### 4.1 基础项
- 越界：`-4.0`。
- 每步基础代价：`-1.0`。
- 朝目标前进奖励：`+0.8 * progress`（`progress = dist(curr,goal)-dist(next,goal)`）。
- 风险惩罚：`-(8.0 * p_comb + 6.0 * p_max)`。

### 4.2 风险阈值惩罚
- `p_comb >= 0.5` 再罚 `-4.0`。
- `p_comb >= 0.8` 再罚 `-8.0`。

### 4.3 终点奖励
- 到达终点：`+120.0`。

### 4.4 反震荡项（纯 RL 内化）
- 原地不动：`-1.5`。
- 最近轨迹重复访问惩罚：按重复次数递增，最高到 `-1.5`。
- `ABAB` 回摆惩罚（回到上上步位置）：`-1.2`。
- 长期无进展惩罚：若未刷新“历史最小到目标距离”，惩罚按步数累增，单步上限 `-2.0`。

这些项都在训练奖励中体现，不依赖推理时规则分支。

---

## 5. 算法与训练流程

### 5.1 网络与学习器
- 主干：`DuelingQNetwork`（Value/Advantage 双头）。
- 目标构造：Double DQN（用 online 选动作，用 target 估值）。
- 损失：`SmoothL1Loss`。
- 优化器：`Adam(lr=1e-4)`。
- 梯度裁剪：`max_norm=10.0`。

### 5.2 经验回放与目标网络
- 回放池容量：`100000`。
- batch 大小：`64`。
- 目标网络同步频率：`2000` 次学习步。

### 5.3 训练超参数（`entry_dqn.py`）
- 训练轮数：`1200 episodes`
- 单轮最大步数：`1200`
- warmup：`1500` 环境步后开始学习
- 学习频率：每 `4` 步尝试一次更新
- 探索：
   - `epsilon_start = 1.0`
   - `epsilon_final = 0.10`
   - `epsilon_decay_steps = 360000`

### 5.4 训练期验证与保存
- 每 30 个 episode 在 `val_scenarios` 上评估；
- 仅 `terminated=True` 记为成功；
- 按“成功率优先、平均步数次优”保存最佳模型到 `dqn_model.pth`。

---

## 6. 评估脚本说明

### 6.1 常规批量评估
`evaluate_dqn_batch.py` 输出：
- `success_rate`
- `avg_steps`
- `avg_max_risk`
- `avg_path_risk`

### 6.2 单扇形专项评估
`evaluate_single_sector_batch.py` 额外输出：
- `avg_abab_count`：ABAB 往返平均次数
- `oscillation_run_rate`：出现过 ABAB 的回合占比

用于专项观察“陷入局部来回震荡”的改善情况。

---

## 7. 可视化说明

`visualize_dqn_path.py` 使用 Tkinter 绘制：
- 网格、起点（绿）、终点（蓝）、敌方扇形风险区（分层着色）、智能体（红）。

命令行参数：
- `--scenario`：场景 JSON 路径
- `--delay`：每步渲染间隔秒数（越小越快）

注意：当前脚本固定读取 `dqn_model.pth`。

---

## 8. 安装与使用

### 8.1 安装依赖
```bash
pip install -r requirements.txt
```

### 8.2 训练
```bash
python entry_dqn.py
```

### 8.3 常规验证
```bash
python evaluate_dqn_batch.py --scenario-dir config/val_scenarios --runs 5 --max-steps 1200
```

### 8.4 单扇形专项验证
```bash
python evaluate_single_sector_batch.py --scenario-dir config/single_sector_scenarios --runs 10 --max-steps 1200
```

### 8.5 可视化
```bash
python visualize_dqn_path.py --scenario config/val_scenarios/val_02_start_enclosed_escape.json --delay 0.03
```

---

## 9. 场景 JSON 格式

最小示例：

```json
{
   "map": {
      "grid_size": 30,
      "start_pos": [0, 0],
      "goal_pos": [29, 29]
   },
   "enemies": [
      {
         "id": 1,
         "pos": [15, 15],
         "theta": 135.0,
         "alpha": 60.0,
         "detection_zones": [
            {"r": 4, "p": 0.85},
            {"r": 7, "p": 0.6}
         ]
      }
   ]
}
```

---

## 10. 常见问题（FAQ）

### Q1: 报错模型维度不匹配怎么办？
近期状态维度已升级到 `STATE_DIM=50`。旧模型可能无法加载，需要重新训练并生成新 `dqn_model.pth`。

### Q2: 为什么“看起来会绕远”但最终成功率更高？
奖励函数把“低暴露风险 + 终局到达”放在更高优先级，策略可能牺牲局部最短路来换取整体成功。

### Q3: 如何继续提升纯 DQN？
推荐优先顺序：
1) n-step return（3 或 5）
2) 优先经验回放（PER）
3) 再升级到 DRQN（GRU/LSTM）

---

## 11. 依赖

见 `requirements.txt`：
- `numpy>=1.24`
- `torch>=2.0`
- `gymnasium>=0.29`

（Tkinter 通常随 Python 自带）
