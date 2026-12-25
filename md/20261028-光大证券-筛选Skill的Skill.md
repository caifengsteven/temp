# 光大证券｜筛选 Skill 的 Skill——优质投研流程过滤器（2026-10-28）

> 类型：AI 工程 / Skill 治理方法论 | 关键词：Skill 泛滥降噪、8 维度 25 项评分卡、4 条一票否决红线、5 阶段流水线、接入决策树

## 1. 一句话概括
投研 Agent 的 Skill 泛滥（大量 SkillHub 条目、质量参差）带来降噪需求。本文给出一个"**筛选 Skill 的 Skill**"：先用 4 条**一票否决红线**（先于打分）淘汰；再对三种形态（A 脚本工程型 / B 流程编排型 / C 算法模型型）做 8 维度 25 项**标准化评分**（满分 100，分 S/A/B/C），再用 **5 阶段流水线**（库初筛 → 形态识别 → 静态审核 → 动态实测 → 分级接入）审核，最后按 **Agent / Skill / 引用** 决策树选接入形式。结论：优质 Skill 的价值是给 AI 装上"纠偏护栏"（独立研判、事实核查、上下文锚定）。

## 2. 报告讲什么

### 2.1 三类顽固缺陷与对应护栏 Skill
| 缺陷 | 表现 | 后果 | 护栏 Skill |
|---|---|---|---|
| 用户迎合 | 问牛市给牛市证据，换问法得相反结论 | 强化确认偏误 | 独立研判（Devil's Advocate） |
| 金融幻觉 | 数据缺失时生成精确但虚假数字（如精确到两位小数的 PE） | 污染估值与投资结论 | 事实核查（Fact Guard） |
| 上下文遗忘 | 长对话遗忘风险偏好/流动性/行业约束，二三十轮后推荐高波动品种 | 推荐与账户不适配资产 | 上下文锚定（Context Anchor） |

### 2.2 先识别形态，再定主审维度
| 形态 | 文件夹里能看到什么 | 本质 | 主审维度 |
|---|---|---|---|
| A 脚本工程型 | scripts/、requirements.txt、config/ | 可执行代码包 | D3/D4/D5（数据接口、复刻、批量） |
| B 流程编排型 | references/、子技能索引、取数优先级 | 写给 Agent 的 SOP | D2（上下文压缩、路由清晰、证据链） |
| C 算法模型型 | 内嵌公式、权重、计算流程 | 可复现量化方法 | D6（公式、单位、不虚构） |

一个 Skill 可兼具多形态：按**主导形态**定主维度，其余为附加维度。

### 2.3 8 维度 25 项评分表（满分 100）
- **D1 运转效率** / **D2 上下文压缩处理** / **D3 数据接口完整性（20%，最高）** / **D4 复刻容易性** / **D5 批量操作稳健性** / **D6 金融正确性** / **D7 安全与合规** / **D8 可维护性（5%）**。
- 计分：每项 0/3/5 分锚点；维度得分 = 该项平均分 ÷ 5 × 权重；总分 = 8 维度之和；S 级须总分达标 + D3、D6 为 S 级硬门槛。
- 锚点示例（D3，占 20%，见图 15）：
  - 3.1 数据源声明：0 未声明 / 3 声明但无兜底 / 5 主源+备源+官方兜底三级；
  - 3.2 字段/口径：0 模糊 / 3 有字段无口径 / 5 字段+口径+单位+频率齐全；
  - 3.3 缺口处理：0 报错跳过 / 3 提示无数据 / 5 说明缺什么、影响哪个判断、替代口径；
  - 3.4 代码映射：0 凭记忆硬编码 代码↔名称 / 3 部分依赖工具 / 5 完全交给数据工具解析。
- 锚点示例（D4）：4.1 依赖可复现（0 无声明 / 3 有声明未锁版本 / 5 锁版本+安装说明）；4.2 输入输出契约（0 不明 / 3 有描述 / 5 参数表+输出格式示例）；4.3 最小可运行示例（0 无 / 3 需改多处 / 5 一条命令跑通）。
- 锚点示例（D5）：5.1 批量查询（0 逐条循环 / 3 有分批 / 5 单次条件查询+结果集交集）；5.2 失败重试（0 立即放弃 / 3 有重试 / 5 2–3 次变体重试+降级）；5.3 断点续跑（0 无 / 3 进度记录 / 5 支持断点续跑且结果幂等）。
- 锚点示例（D6）：6.1 单位/币种/期间（关键节点强制单位校验）；6.2 时间口径（严格区分报告期/数据期/交易日）；6.3 计算可复现（公式+输入+中间结果全展示）；6.4 数据不虚构（强制"无数据即告知"）。

### 2.4 四条一票否决红线（先于打分；正则自动扫描 + 人工复核）
| 红线 | 扫描特征（示意） | 命中后 |
|---|---|---|
| 代码↔名称硬编码 | `\d{6}\s*[=:：]\s*[\u4e00-\u9fa5]{2,}` | 人工复核，确认即否决 |
| 密钥明文 | `(api_key|token|secret)\s*=\s*['"]` | 人工复核，确认即否决 |
| 全量拉取再过滤 | 先出现"全部/全市场/get_all"，后接本地 filter | 复核取数逻辑 |
| 数据虚构 | 全文未出现"数据缺失/无数据即告知/禁止估算" | 有虚构风险且缺缺数告知机制时否决 |

> 正则只负责找可疑行，最终判定由人工复核，避免误杀。

### 2.5 D3 延伸：数据接口三项交叉测试
- **同一数据交叉核验**：同一股票/日期/前复权，比对不同平台返回值（口径差异）；
- **Point-in-Time 测试**：平台能否提供当时可见数据（避免事后修订值污染回测）；
- **完整样本测试**：是否保留退市公司与完整历史（避免幸存者偏差）。
- 对六类数据平台测评：**数据质量（复权、PIT、字段）权重最高 25%**。

### 2.6 五阶段流水线
1. **阶段 0 库初筛**（秒级，仅凭 description 与目录）：description 完整性（含触发场景+输入+输出，否则退回补全）→ 是否金融相关（命中金融关键词）→ 是否存在红线疑点（转人工）。
2. **阶段 1 形态识别**（A/B/C）。
3. **阶段 2 静态审核**：SKILL.md 三层核查（Frontmatter / 正文 / 目录结构）+ 红线正则扫描。
   - Frontmatter 必查：`name` 唯一无空格、`description` 含触发场景+输入+输出；加分：`version`、`allowed-tools`、`license`。
   - 正文必查：数据源声明（主+备+兜底）、取数优先级、字段口径（名+口径+单位+频率）、缺数据怎么办、输入输出契约（参数表+输出格式）、错误处理（on_error 分支/降级）、合规声明（"不构成投资建议"）。
   - 目录检查：scripts/ 可执行、requirements.txt 锁版本、references/ 路由索引、config/ 密钥外置、examples。
4. **阶段 3 动态实测**五项测试：**冒烟**（最小输入跑通）、**批量**（10–50 标的，是否卡住/超时）、**边界**（空输入、错误代码，是否优雅降级）、**复现**（换环境重跑）、**上下文**（大文件是否爆 token）。
5. **阶段 4 分级接入**：S 级进核心池、A 级可用、B 级待改进池、C 级淘汰；脚本型接入 CI 跑冒烟测试；S 级每季度复检。

### 2.7 接入形式决策树（Agent / Skill / 引用）
| 维度 | 独立 Agent | Skill | 引用 |
|---|---|---|---|
| 本质 | 独立上下文专家 | 注入主 Agent 的指令集 | 被其他 Skill 调用的子模块 |
| 上下文隔离 | 完全隔离 | 占用主上下文 | 按需加载 |
| 适合 | 多步复杂任务 | 单一明确任务 | 共享数据字典/字段映射 |
| 判断标准 | 步骤 >8、需结果隔离、多专家协作、低频深度 | ≤8 步、高频轻量 | 会被多个 Skill 复用 |
- 决策树：Q1 需要独立上下文窗口？→ Agent；Q2 单一明确可即时完成？→ Q3 会被多个 Skill 复用？→ 引用 / 独立 Skill；否则编排型 Skill（内部路由多个子技能）。

### 2.8 接入之后的 AI 参与度三档
- **AI 全自动**：分析师不介入，AI 直接基于文本计算分值；
- **AI 半自动**：分析师定义评判逻辑与定量框架，AI 按框架学习文本与分值对照；
- **AI 辅助人工**：分析师完全制定评分标准，AI 仅执行打分计算。
- 宏观预测：**自主学习法**（投喂历史数据让 AI 学季节性/趋势）vs **框架引导法**（额外输入人工估算框架）。

## 3. 如何实现（可直接做成一个 Skill）

### 3.1 目录
```
skill_filter/
├─ SKILL.md                 # 说明书（含触发词：审核 skill / 筛选 skill / skill 评分卡）
├─ config.yaml              # 8 维度权重、25 项、红线正则
├─ scripts/
│   ├─ audit.py             # 静态审核 + 评分卡
│   ├─ redline_scan.py      # 红线正则扫描
│   └─ dynamic_test.py      # 冒烟/批量/边界/复现/上下文
└─ templates/report.md      # 评分卡输出模板
```

### 3.2 红线正则（Python）
```python
import re
REDLINES = {
  "hardcoded_code_name": r"\d{6}\s*[=:：]\s*[\u4e00-\u9fa5]{2,}",
  "plaintext_secret":    r"(api_key|token|secret)\s*=\s*['\"]",
  "fetch_all_then_filter": r"(全部|全市场|get_all)[\s\S]{0,200}?(filter|筛选|过滤)",
  "fabrication_no_guard": None,   # 特殊：全文未出现“数据缺失/无数据即告知/禁止估算”
}
def scan(text):
    hits = {k: re.findall(p, text) for k, p in REDLINES.items() if p}
    hits["fabrication_no_guard"] = not re.search(r"(数据缺失|无数据即告知|禁止估算)", text)
    return hits
```

### 3.3 SKILL.md 检查清单（自动）
```python
def check_frontmatter(md):
    fm = parse_yaml_frontmatter(md)
    return {
      "name": bool(fm.get("name")) and " " not in fm["name"],
      "description": all(x in fm.get("description","") for x in ["场景","输出"]),  # 关键词版/LLM 版
      "version": bool(fm.get("version")),
      "allowed_tools": bool(fm.get("allowed-tools")),
    }
def check_body(md):
    return {
      "data_sources": "数据来源" in md or "数据源" in md,
      "priority": any(k in md for k in ["优先级","主源"]),
      "field_spec": any(k in md for k in ["口径","单位","频率"]),
      "missing_data": any(k in md for k in ["缺数据","无数据"]),
      "io_contract": "输入" in md and "输出" in md,
      "error_handling": any(k in md for k in ["on_error","降级","重试"]),
      "disclaimer": "不构成投资建议" in md,
    }
```

### 3.4 评分卡
```python
WEIGHTS = {"D1":..., "D2":..., "D3":0.20, "D4":..., "D5":..., "D6":..., "D7":..., "D8":0.05}
# 每项 0/3/5 → 维度得分 = mean(items)/5*weight；总分=Σ维度
def grade(total, d3, d6):
    if d3 < 4 or d6 < 4: return "C（硬门槛未过）"
    if total >= 85: return "S"
    if total >= 70: return "A"
    if total >= 55: return "B"
    return "C"
```

### 3.5 输出报告模板（节选）
```markdown
## Skill 审核报告：{name}
- 形态：A/B/C | 总分：xx/100 | 等级：S/A/B/C
- 红线：{命中项及原文行}
- 评分项明细：| 维度 | 得分 | 依据 |
- 动态实测：冒烟 ✅/❌ 批量 ✅/❌ 边界 ✅/❌ 复现 ✅/❌ 上下文 ✅/❌
- 接入建议：独立 Agent / Skill / 引用 / 编排型 Skill
```

### 3.6 动态测试（pytest 风格）
```python
def dynamic_tests(skill):
    run_smoke(skill, last_n_days=1)                 # 最小输入
    run_batch(skill, codes=random.sample(POOL, 30)) # 10–50 标的，超时 120s
    assert gracefully_handles(empty_input=True)
    assert gracefully_handles(bad_code="000000")
    assert reproduces_in_clean_env(skill)           # 新建 venv 重跑
    assert token_usage(giant_report) < LIMIT
```

## 4. 落地清单
1. 建 `skill_filter/`，把上面的正则/检查/评分卡写进 `scripts/`。
2. 对现有 Skill 库（如 SkillHub、本地 Markdown 库）批量跑 `audit.py`，输出 S/A/B/C 分级表。
3. 对所有 S/A 级 Skill 跑 5 项动态测试。
4. 为自家投研 Skill（如 #2 的研报信心/想象力/确定性）按 SKILL.md 规范补齐 frontmatter、数据源声明、缺数处理、合规声明。
5. 接入形式按决策树选择；共享字段/口径字典做成"引用"。

## 5. 风险与局限
- 评分表锚点是示意，需按团队口径细化；正则只找可疑行，需人工复核。
- 动态测试依赖执行环境，存在安全风险（需沙箱）。
- 方法的"正确性"不等于"收益性"：通过审核的 Skill 仍可能输出错误投资结论。
- 各平台数据口径不同（复权、PIT、退市样本）需在 Skill 中明确声明。
