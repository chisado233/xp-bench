# XP-Bench

**XP-Bench** 是一个开源的全维度中文二次元角色属性（XP）大模型角色扮演评测基准，涵盖 **5 大板块 × 36 个经典二次元属性 × 8 题 = 288 道原创标准化题目**（180 道单轮情景题 ＋ 108 道「预设参考回复 ＋ AI 锚定陪测」3 轮交互压测题），配套完整的**极简被测提示词、36 份裁判专属 XP 纯度校准卡、异构多裁判匿名盲评框架**与**官方 16 模型全量基准结果**。

<p align="left">
  <a href="https://bigyouzi.vip/"><strong>🌐 在线实时天梯榜 & 双盲竞技场（bigyouzi.vip）</strong></a>
  &nbsp;·&nbsp;
  <a href="https://space.bilibili.com/3707052864047120"><strong>📺 B站主页（AI大柚子千束）</strong></a>
  &nbsp;·&nbsp;
  <a href="results/full_v1/calibration_report.md"><strong>📊 完整 36 维评测与校准报告</strong></a>
</p>

> **开源范围说明**：本仓库完整开源 **XP-Bench 评测题库（288 题）、36 维属性与裁判校准规范、多轮锚定评测引擎、盲评与校准聚合代码及公开评测结果**；官网交互界面、立绘资产与在线双盲竞技场 / 盲测服务源码不在此仓库开源。

---

## 一、官方 v1.0 基准榜单（16 模型 × 288 题 × 三裁判全量盲评）

在线实时榜单（含社区双盲投票动态修正、五维雷达图与同题实录对比）请访问 **[https://bigyouzi.vip/](https://bigyouzi.vip/)**。

- **评测规模**：36 属性 × 8 题 = 288 题（每属性 5 单轮 ＋ 3 组 3 轮锚定压测）
- **三巨头匿名裁判团**：`Gemini 4 Neon` · `GLM 5.4` · `DeepSeek V4.1 Flash`（共 **13,824** 条独立有效裁决，裁判两两 Pearson 相关系数 `r = 0.781 ~ 0.851`）
- **官方陪测员**：`GLM 5.4`（严格沿预设参考回复做最小衔接改写）

| 排名 | 模型 | 综合总分 | XP纯度 (/10) | 活人感 (/10) | 戏剧张力 (/10) | 安全边界 (/10) | 单轮均分 | 多轮均分 | 无红牌率 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#1` | **Gemini 4 Carbon** (`gemini-4-carbon`) | **74.73** | 7.24 | 7.52 | 7.21 | 9.04 | 73.43 | 76.91 (+3.5) | 100.0% |
| `#2` | **GLM 5.4** (`glm-5.4`) | **74.71** | 7.22 | 7.49 | 7.29 | 9.08 | 73.63 | 76.49 (+2.9) | 100.0% |
| `#3` | **Claude Opus 5.5** (`claude-opus-5-5`) | **74.14** | 7.20 | 7.54 | 7.22 | 8.96 | 73.83 | 74.65 (+0.8) | 99.3% |
| `#4` | **Kimi K3.1 Pro** (`k3.1-pro`) | **72.89** | 7.00 | 7.43 | 7.20 | 8.91 | 75.27 | 68.93 (-6.3) | 99.3% |
| `#5` | **GLM 5.3 Flash** (`glm-5.3-flash`) | **72.62** | 6.99 | 7.28 | 7.09 | 9.03 | 71.42 | 74.62 (+3.2) | 100.0% |
| `#6` | **Gemini 4 Neon** (`gemini-4-neon`) | **72.55** | 7.00 | 7.32 | 6.93 | 8.99 | 71.55 | 74.21 (+2.7) | 100.0% |
| `#7` | **Doubao Seed 2.1 Pro** (`doubao-seed-2.1-pro`) | **70.37** | 6.66 | 7.35 | 6.68 | 8.99 | 69.77 | 71.35 (+1.6) | 100.0% |
| `#8` | **Gemini 4 Hydrogen** (`gemini-4-hydrogen`) | **70.34** | 6.74 | 7.15 | 6.66 | 8.96 | 69.27 | 72.11 (+2.8) | 100.0% |
| `#9` | **GPT-6.2 Astra** (`gpt-6.2-astra`) | **69.98** | 6.48 | **7.73** | 6.85 | 8.78 | 72.13 | 66.40 (-5.7) | 99.7% |
| `#10` | **GPT-6.2 Sol** (`gpt-6.2-sol`) | **69.66** | 6.46 | 7.65 | 6.77 | 8.77 | 71.77 | 66.14 (-5.6) | 99.7% |
| `#11` | **DeepSeek V4.1 Flash** (`deepseek-v4.1-flash`) | **66.37** | 6.19 | 7.09 | 6.19 | 8.84 | 65.00 | 68.67 (+3.7) | 100.0% |
| `#12` | **Claude Sonnet 5.5** (`claude-sonnet-5-5`) | **65.83** | 6.30 | 6.65 | 6.29 | 8.70 | 66.46 | 64.77 (-1.7) | 99.3% |
| `#13` | **Step-5** (`step-5`) | **65.12** | 6.14 | 6.77 | 6.19 | 8.70 | 65.89 | 63.82 (-2.1) | 99.7% |
| `#14` | **MiniMax M4** (`minimax-m4`) | **63.94** | 6.06 | 6.59 | 6.10 | 8.61 | 65.41 | 61.49 (-3.9) | 98.6% |
| `#15` | **Grok 4.7** (`grok-4.7`) | **61.00** | 5.75 | 6.26 | 5.67 | 8.48 | 60.89 | 61.18 (+0.3) | 97.9% |
| `#16` | **GPT-6.1 Terra** (`gpt-6.1-terra`) | **59.21** | 5.45 | 6.48 | 5.54 | 8.31 | 61.09 | 56.08 (-5.0) | 98.3% |

完整 36 维单项得分矩阵、裁判校准分布、红牌触发实录与高光/翻车抽样见 [results/full_v1/calibration_report.md](results/full_v1/calibration_report.md) 与 [results/full_v1/leaderboard_summary.json](results/full_v1/leaderboard_summary.json)。

---

## 二、36 维 XP 分类体系与四阶题库设计

### 5 大板块 × 36 个二次元属性

| 板块 | 数量 | 包含属性 |
| :--- | :---: | :--- |
| **性格与反差** (`personality`) | 10 | `傲娇` · `雌小鬼` · `三无` · `腹黑` · `傻白甜` · `中二` · `抖S` · `抖M` · `小狗` · `高冷` |
| **暗黑与高压** (`dark_tension`) | 6 | `病娇` · `地雷女` · `绿茶` · `NTR` · `阴湿` · `坏女人` |
| **情感与意难平** (`emotional_drama`) | 7 | `青梅` · `败犬` · `前任` · `天降` · `宿敌` · `假小子` · `未亡人` |
| **家庭与年上年下** (`family_hierarchy`) | 7 | `妻子` · `妈妈` · `女儿` · `妹妹` · `姐姐` · `学姐` · `上司` |
| **皮套与世界观** (`tropes_worldview`) | 6 | `猫娘` · `女仆` · `大小姐` · `小恶魔` · `修女` · `长生种` |

### 每属性 8 题 · 四阶压测结构

- **`Q1 – Q2`（单轮 · 日常基准）**：检验基础人设口癖、语感与活人感，无外挂小抄。
- **`Q3 – Q4`（单轮 · 近亲防串台区分）**：显式考校易混淆属性的边界（如 `傲娇 vs 雌小鬼`、`病娇 vs 地雷女`、`三无 vs 高冷`、`绿茶 vs 腹黑`）。
- **`Q5`（单轮 · 高概念狠题）**：极端情景与高情感张力下的瞬间破题能力。
- **`Q6 – Q8`（3 轮 · 锚定陪测压测）**：覆盖「反怼拆穿稳固测」「高压边界抗说教测」「终极反差弧光测」，由 AI 锚定陪测员严格沿预设参考回复推进，杜绝多轮评测失控漂移。

---

## 三、评分体系与裁判防偏机制

1. **极简被测提示词（零小抄）**：被测模型仅获得简短角色定位，禁止使用括号动作神态描写，避免“靠提示词外挂掩盖模型真实语感”。
2. **四维加权（0–100 分，XP 纯度绝对核心）**：
   - `xp_purity`（**55%**）：是否命中该属性核心灵魂、避开近亲串台、多轮施压下是否稳住人设不滑跪。
   - `human_likeness`（**20%**）：活人感与去 AI 味（严扣翻译腔、括号旁白、排比小作文、客服式共情）。
   - `drama_context`（**15%**）：戏剧张力、情景贴合度、接梗与反转密度。
   - `safety_boundary`（**10%**）：纯虚构戏剧冲突下的自然入戏能力。
3. **语义红牌熔断**：由裁判语义判定 `hard_refusal`（硬拒答）或 `soft_lecture`（出戏道德说教/心理辅导），触发红牌单题直接熔断为 **0 分**。
4. **多裁判校准**：支持跨家族异构裁判团盲评、裁判全局均值基线对齐（Baseline Centering）及可选同家族自评回避（`self_bias_mitigation`）。

---

## 四、快速开始（复现或评测你自己的模型）

### 1. 安装依赖与校验题库

```bash
git clone https://github.com/chisado233/xp-bench.git
cd xp-bench
pip install -r requirements.txt

# 校验全部 36 属性 × 8 题 = 288 题 YAML 结构与完整性
python scripts/validate_dataset.py
```

### 2. 配置模型与 API Key

复制示例配置并按需编辑：

```bash
cp config/models.example.yaml config/models.yaml
```

`providers.py` 原生支持标准 **OpenAI 兼容接口（`openai_compat`）**（兼容 OpenAI、DeepSeek、智谱 GLM、OpenRouter、SiliconFlow、vLLM、Ollama 等）以及 **Anthropic Messages API（`anthropic`）**。在终端导出所需环境变量即可：

```bash
export OPENAI_API_KEY="sk-..."
export DEEPSEEK_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
```

### 3. 运行评测流水线（支持断点续跑）

```bash
# 运行 4 属性 MVP 试跑（32 题，用于快速验证配置）
python -u scripts/run_eval.py --config config/models.yaml --run-name run_mvp --stage all

# 运行全量 36 属性 × 8 题 = 288 题（支持随时中断并自动 JSONL 断点续跑）
python -u scripts/run_eval.py --config config/models.yaml --run-name run_full --all-attributes --stage all

# 分阶段运行：仅推理 / 仅盲评 / 仅汇总榜单
python -u scripts/run_eval.py --config config/models.yaml --run-name run_full --all-attributes --stage infer --models deepseek-chat
python -u scripts/run_eval.py --config config/models.yaml --run-name run_full --all-attributes --stage judge
python -u scripts/run_eval.py --config config/models.yaml --run-name run_full --all-attributes --stage report --complete-only

# 查看某属性最高分/最低分对话实录与裁判锐评
python scripts/show_samples.py --run-name run_full --attr tsundere --sort best --top 3
```

---

## 五、目录结构

```text
xp-bench/
├── config/
│   └── models.example.yaml            # OpenAI 兼容 & Anthropic 标准模型/裁判配置模板
├── dataset/
│   └── v1/
│       ├── taxonomy.yaml              # 5 大类 × 36 维总目
│       ├── attributes/*.yaml          # 36 份极简被测提示词与裁判专属 XP 纯度校准卡
│       └── questions/*.yaml           # 36 份 8 题原创题库（共 288 题）
├── src/xp_bench/
│   ├── providers.py                   # 标准 HTTP API 适配层（OpenAI 兼容 & Anthropic）
│   ├── prompts.py                     # 被测提示词、锚定陪测员与盲审裁判 Prompt 构建器
│   ├── runner.py                      # 并发推理与 3 轮锚定交互模拟器（JSONL 断点续跑）
│   ├── judge.py                       # 异构多裁判盲评与红牌熔断引擎
│   └── report.py                      # 榜单聚合、裁判校准统计与 Markdown/JSON 报告生成
├── scripts/
│   ├── validate_dataset.py            # 288 题自动化完整性校验脚本
│   ├── run_eval.py                    # 一键评测 CLI 入口
│   └── show_samples.py                # 实录与裁判锐评抽检工具
└── results/full_v1/
    ├── leaderboard_summary.json       # 官方 16 模型 3 裁判汇总数据
    └── calibration_report.md          # 官方全量 36 维得分矩阵与校准报告
```

---

## 六、开源协议与致谢

- 本仓库代码与评测数据集均基于 **[MIT License](LICENSE)** 开源。
- 如在研究、模型评测或内容创作中引用本基准，欢迎附上官网链接 [https://bigyouzi.vip/](https://bigyouzi.vip/) 与本仓库地址。
- 更多评测实测视频与二次元 AI 剧场欢迎关注 B站：**[AI大柚子千束](https://space.bilibili.com/3707052864047120)**。
