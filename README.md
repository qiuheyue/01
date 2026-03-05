# 南京二手房可视化分析与智能推荐系统

这是一个可在 **PyCharm** 中直接运行的完整项目，基于 `nanjing.csv` 数据实现：

- 房源查询（按区域、总价、关键词筛选）
- 房源统计（全局指标 + 区域对比）
- 房价预测（输入房源信息，预测单价/总价）
- 房源分析（面积、单价、户型关联分析）
- 可视化房源大屏（地图 + 趋势图）
- 大模型对话推荐（可接 OpenAI 兼容接口）

## 1. 项目结构

```text
01/
├── app.py
├── nanjing.csv
├── requirements.txt
└── src/
    ├── chat_engine.py
    ├── data_utils.py
    └── modeling.py
```

## 2. 运行方式（PyCharm）

1. 使用 PyCharm 打开项目目录。
2. 配置 Python 解释器（建议 3.10+）。
3. 安装依赖：

```bash
pip install -r requirements.txt
```

4. 运行：

```bash
streamlit run app.py
```

浏览器打开后即可使用侧边栏导航到各模块。

## 3. 数据格式

CSV 需包含以下字段（项目已内置示例 `nanjing.csv`）：

- `Title`
- `Type`
- `Area`
- `Orientation`
- `Floor`
- `Build Year`
- `Price per sqm`
- `Total Price`
- `Community`
- `Address`

## 4. 接入大模型（可选）

默认提供本地规则回答。若要启用大模型，请配置环境变量：

```bash
export OPENAI_API_KEY=你的key
export OPENAI_BASE_URL=你的兼容接口地址   # 可选
export OPENAI_MODEL=gpt-4o-mini          # 可选
```

之后在“智能问答推荐”模块中即可使用自然语言交互。

## 5. 说明

- 地图模块根据南京各区中心点做聚合展示，用于宏观市场洞察。
- 预测模块使用随机森林回归，自动输出 MAE / R² 评估指标。
- 若替换为你自己的 `nanjing.csv`，系统会自动按字段解析并重建分析。
