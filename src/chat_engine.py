from __future__ import annotations

import os

import pandas as pd
from openai import OpenAI


SYSTEM_PROMPT = """你是南京二手房数据分析助手。请结合用户问题和提供的数据摘要，给出清晰、可执行的建议。
如果用户询问推荐，请明确预算、区域、面积和户型建议。
如果问题超出数据范围，请直接说明并给出下一步可采集的数据建议。"""


def _build_context(df: pd.DataFrame) -> str:
    district_stats = (
        df.groupby("district", dropna=False)
        .agg(
            listings=("Title", "count"),
            avg_unit_price=("unit_price", "mean"),
            avg_total_price=("total_price", "mean"),
            avg_area=("area_sqm", "mean"),
        )
        .sort_values("listings", ascending=False)
        .head(8)
        .reset_index()
    )
    return district_stats.to_csv(index=False)


def _fallback_answer(user_query: str, df: pd.DataFrame) -> str:
    avg_price = df["unit_price"].mean()
    hot_district = df["district"].value_counts().index[0]
    return (
        f"当前数据集中均价约 {avg_price:,.0f} 元/㎡，挂牌最活跃区域是 {hot_district}。"
        f"\n你问的是：{user_query}。\n"
        "建议你先明确预算、通勤区域和面积需求，我可以继续给出分区域推荐。"
    )


def answer_question(user_query: str, df: pd.DataFrame) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    if not api_key:
        return _fallback_answer(user_query, df)

    try:
        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)

        completion = client.chat.completions.create(
            model=model,
            temperature=0.4,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"数据摘要CSV:\n{_build_context(df)}\n\n用户问题：{user_query}",
                },
            ],
        )
        return completion.choices[0].message.content or _fallback_answer(user_query, df)
    except Exception:
        return _fallback_answer(user_query, df)
