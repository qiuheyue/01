from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from src.chat_engine import answer_question
from src.data_utils import DISTRICT_CENTERS, load_and_prepare_data, summary_stats
from src.modeling import predict_price, train_models

st.set_page_config(page_title="南京二手房可视化与智能推荐", layout="wide")

DATA_PATH = Path("nanjing.csv")


@st.cache_data
def get_data(path: Path) -> pd.DataFrame:
    return load_and_prepare_data(path)


@st.cache_resource
def get_models(df: pd.DataFrame):
    return train_models(df)


def main() -> None:
    st.title("南京二手房市场洞察平台")
    st.caption("可视化分析 + 对话推荐 + 房价预测")

    if not DATA_PATH.exists():
        st.error("未找到 `nanjing.csv`，请将数据文件放到项目根目录。")
        st.stop()

    df = get_data(DATA_PATH)
    summary = summary_stats(df)

    menu = st.sidebar.radio(
        "功能导航",
        ["房源查询", "房源统计", "房价预测", "房源分析", "可视化房源（大屏）", "智能问答推荐"],
    )

    if menu == "房源查询":
        render_search(df)
    elif menu == "房源统计":
        render_stats(df, summary)
    elif menu == "房价预测":
        render_prediction(df)
    elif menu == "房源分析":
        render_analysis(df)
    elif menu == "可视化房源（大屏）":
        render_dashboard(df)
    elif menu == "智能问答推荐":
        render_chat(df)


def render_search(df: pd.DataFrame) -> None:
    st.header("房源查询")
    districts = ["全部"] + sorted(df["district"].dropna().unique().tolist())
    selected_district = st.selectbox("按区域筛选", districts)
    price_range = st.slider(
        "总价范围（万元）",
        float(df["total_price"].min()),
        float(df["total_price"].max()),
        (float(df["total_price"].quantile(0.1)), float(df["total_price"].quantile(0.9))),
    )
    keyword = st.text_input("关键词（标题/小区）")

    filtered = df.copy()
    if selected_district != "全部":
        filtered = filtered[filtered["district"] == selected_district]
    filtered = filtered[filtered["total_price"].between(price_range[0], price_range[1])]
    if keyword:
        filtered = filtered[
            filtered["Title"].str.contains(keyword, na=False)
            | filtered["Community"].str.contains(keyword, na=False)
        ]

    st.write(f"共找到 **{len(filtered)}** 套房源")
    st.dataframe(
        filtered[
            [
                "Title",
                "district",
                "Type",
                "area_sqm",
                "Orientation",
                "Floor",
                "unit_price",
                "total_price",
                "Community",
            ]
        ].rename(columns={"area_sqm": "面积(㎡)", "unit_price": "单价(元/㎡)", "total_price": "总价(万元)"}),
        use_container_width=True,
    )


def render_stats(df: pd.DataFrame, summary) -> None:
    st.header("房源统计")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("总房源数", summary.total_listings)
    col2.metric("平均单价(元/㎡)", f"{summary.avg_unit_price:,.0f}")
    col3.metric("平均总价(万元)", f"{summary.avg_total_price:,.1f}")
    col4.metric("面积中位数(㎡)", f"{summary.median_area:,.1f}")

    district_group = (
        df.groupby("district", as_index=False)
        .agg(listings=("Title", "count"), avg_unit_price=("unit_price", "mean"), avg_total_price=("total_price", "mean"))
        .sort_values("listings", ascending=False)
    )

    c1, c2 = st.columns(2)
    with c1:
        fig1 = px.bar(district_group, x="district", y="listings", title="区域房源数量")
        st.plotly_chart(fig1, use_container_width=True)
    with c2:
        fig2 = px.bar(district_group, x="district", y="avg_unit_price", title="区域平均单价")
        st.plotly_chart(fig2, use_container_width=True)


def render_prediction(df: pd.DataFrame) -> None:
    st.header("房价预测")
    try:
        bundle = get_models(df)
    except ValueError as e:
        st.warning(str(e))
        return

    st.caption(
        f"模型评估：单价 MAE={bundle.metrics['unit_mae']:.0f}, R²={bundle.metrics['unit_r2']:.2f}; "
        f"总价 MAE={bundle.metrics['total_mae']:.1f}, R²={bundle.metrics['total_r2']:.2f}"
    )

    col1, col2, col3 = st.columns(3)
    district = col1.selectbox("区域", sorted(df["district"].dropna().unique()))
    area_sqm = col2.number_input("面积(㎡)", min_value=20.0, max_value=300.0, value=90.0)
    orientation = col3.selectbox("朝向", sorted(df["Orientation"].dropna().unique()))

    col4, col5, col6 = st.columns(3)
    rooms = col4.number_input("室", min_value=1, max_value=8, value=2)
    halls = col5.number_input("厅", min_value=0, max_value=4, value=1)
    bathrooms = col6.number_input("卫", min_value=1, max_value=4, value=1)

    col7, col8, col9 = st.columns(3)
    floor_level = col7.selectbox("楼层类别", ["高层", "中层", "低层", "未知"])
    total_floors = col8.number_input("总楼层", min_value=1, max_value=60, value=18)
    house_age = col9.number_input("房龄", min_value=0, max_value=80, value=15)

    if st.button("开始预测", type="primary"):
        features = {
            "district": district,
            "area_sqm": area_sqm,
            "rooms": rooms,
            "halls": halls,
            "bathrooms": bathrooms,
            "floor_level": floor_level,
            "total_floors": total_floors,
            "house_age": house_age,
            "Orientation": orientation,
        }
        unit_price, total_price = predict_price(bundle, features)
        st.success(f"预测单价：{unit_price:,.0f} 元/㎡")
        st.success(f"预测总价：{total_price:,.1f} 万元")


def render_analysis(df: pd.DataFrame) -> None:
    st.header("房源分析")

    c1, c2 = st.columns(2)
    with c1:
        fig_area = px.histogram(df, x="area_sqm", nbins=30, title="面积分布")
        st.plotly_chart(fig_area, use_container_width=True)
    with c2:
        fig_price = px.histogram(df, x="unit_price", nbins=30, title="单价分布")
        st.plotly_chart(fig_price, use_container_width=True)

    room_price = (
        df.groupby("rooms", as_index=False)
        .agg(avg_unit_price=("unit_price", "mean"), avg_total_price=("total_price", "mean"), count=("Title", "count"))
        .sort_values("rooms")
    )
    fig_room = px.line(room_price, x="rooms", y=["avg_unit_price", "avg_total_price"], markers=True, title="户型与价格关系")
    st.plotly_chart(fig_room, use_container_width=True)


def render_dashboard(df: pd.DataFrame) -> None:
    st.header("可视化房源（大屏）")

    top = st.columns(3)
    top[0].metric("挂牌总量", len(df))
    top[1].metric("高单价房源占比", f"{(df['unit_price'] > df['unit_price'].quantile(0.75)).mean() * 100:.1f}%")
    top[2].metric("主力面积段", f"{df['area_sqm'].median():.0f}㎡左右")

    map_df = (
        df.dropna(subset=["lat", "lon"])
        .groupby(["district", "lat", "lon"], as_index=False)
        .agg(listings=("Title", "count"), avg_unit_price=("unit_price", "mean"))
    )

    layer = pdk.Layer(
        "ColumnLayer",
        map_df,
        get_position="[lon, lat]",
        get_elevation="avg_unit_price / 8",
        elevation_scale=20,
        radius=1600,
        get_fill_color="[255 - listings*2, 120, 220, 180]",
        pickable=True,
        auto_highlight=True,
    )

    view_state = pdk.ViewState(latitude=32.05, longitude=118.79, zoom=9, pitch=45)
    st.pydeck_chart(
        pdk.Deck(
            layers=[layer],
            initial_view_state=view_state,
            tooltip={"text": "区域: {district}\n房源: {listings}\n均价: {avg_unit_price}"},
        )
    )

    trend = (
        df.dropna(subset=["build_year"])
        .groupby("build_year", as_index=False)
        .agg(avg_unit_price=("unit_price", "mean"), count=("Title", "count"))
        .sort_values("build_year")
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=trend["build_year"], y=trend["avg_unit_price"], mode="lines+markers", name="均价"))
    fig.add_trace(go.Bar(x=trend["build_year"], y=trend["count"], name="挂牌量", opacity=0.3, yaxis="y2"))
    fig.update_layout(
        title="建造年份与价格/挂牌量",
        yaxis=dict(title="均价(元/㎡)"),
        yaxis2=dict(title="挂牌量", overlaying="y", side="right"),
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_chat(df: pd.DataFrame) -> None:
    st.header("智能问答推荐")
    st.caption("支持自然语言问答（可接入 OpenAI 兼容接口）")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])

    question = st.chat_input("例如：预算300万，鼓楼或建邺，推荐哪些面积和户型？")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        answer = answer_question(question, df)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)


if __name__ == "__main__":
    main()
