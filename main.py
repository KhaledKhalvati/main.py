import pandas as pd
import streamlit as st

st.set_page_config(page_title="My Data Quest", layout="wide")

# 1. THE QUESTION
st.title("Do video game genres differ in sales, and which genre has grown the most from 2012 to 2026?")
st.caption("By Khaled · Dataset: Video Game Sales")

# 2. LOAD THE DATA
@st.cache_data
def load_data():
    return pd.read_csv("video_game_sales.csv")

df = load_data()
with st.expander("Peek at the raw data"):
    st.dataframe(df.head(20))
    st.write("Missing values:", df.isna().sum())

# 3. CLEAN IT
clean = df.copy()
text_cols = clean.select_dtypes(include=["object", "string"]).columns
clean[text_cols] = clean[text_cols].apply(lambda col: col.str.strip())
clean["platform"] = clean["platform"].str.title()
clean["release_year"] = pd.to_datetime(clean["release_year"].astype("Int64").astype("string"), format="%Y", errors="coerce")

# Sales are needed for the comparisons, so remove rows without sales; fill missing
# critic scores with the median score instead of losing otherwise useful games.
clean = clean.dropna(subset=["units_sold_thousands"])
clean["critic_score"] = clean["critic_score"].fillna(clean["critic_score"].median())

# Remove impossible values and duplicate game records.
clean = clean[
    clean["units_sold_thousands"].ge(0)
    & clean["price_usd"].ge(0)
    & clean["critic_score"].between(0, 100)
    & clean["user_score"].between(0, 10)
    & clean["release_year"].notna()
]
clean = clean.dropna().drop_duplicates()

# 4. CHARTS
st.header("What the data shows")
numeric_cols = clean.select_dtypes(include="number").columns.tolist()
category_cols = clean.select_dtypes(include=["object", "string", "category"]).columns.tolist()
 
if numeric_cols:
    value_col = next((c for c in numeric_cols if "global" in str(c).lower() and "sales" in str(c).lower()), numeric_cols[0])
    if category_cols:
        category_col = next((c for c in category_cols if "genre" in str(c).lower()), category_cols[0])
        chart_data = clean[[category_col, value_col]].dropna()
        chart_data = chart_data.groupby(category_col, as_index=False)[value_col].sum()
        chart_data = chart_data.sort_values(value_col, ascending=False).head(15)
        st.subheader(f"Bar chart: {value_col} by {category_col}")
        st.bar_chart(chart_data.set_index(category_col))
    else:
        st.info("A category column is needed for the bar chart.")

    year_col = next((c for c in clean.columns if "year" in str(c).lower()), None)
    if year_col:
        yearly = clean[[year_col, value_col]].dropna().groupby(year_col, as_index=False)[value_col].sum().sort_values(year_col)
        st.subheader(f"Line chart: {value_col} over {year_col}")
        st.line_chart(yearly.set_index(year_col))
    else:
        st.info("A year column is needed for the line chart.")

    if len(numeric_cols) >= 2:
        x_col = next((c for c in numeric_cols if c != value_col and "na_sales" in str(c).lower()), next(c for c in numeric_cols if c != value_col))
        st.subheader(f"Scatter chart: {value_col} vs. {x_col}")
        st.scatter_chart(clean, x=x_col, y=value_col)
    else:
        st.info("Two numeric columns are needed for the scatter chart.")

    if category_cols and year_col:
        area_data = clean.groupby([year_col, category_col])[value_col].sum().unstack(fill_value=0).sort_index()
        st.subheader(f"Area chart: {value_col} over time by {category_col}")
        st.area_chart(area_data)
else:
    st.info("The dataset needs at least one numeric column to make charts.")

# 5. THE ANSWER
st.header("The answer")
st.success("The genres differ a lot in sales: Battle Royale has the highest total at 40,595.5 thousand copies. It also had the biggest increase, rising from 0 in 2012 to 8,500.7 thousand copies in 2025; the dataset has no 2026 data.")
