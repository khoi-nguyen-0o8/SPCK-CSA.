import pandas as pd
import streamlit as st

st.set_page_config(page_title="Phân Tích Thời Tiết & AQI", layout="wide")

st.title("🌤️ Phân Tích Dữ Liệu Thời Tiết & Chất Lượng Không Khí")
st.subheader("Chuyển đổi từ notebook phân tích sang ứng dụng Streamlit")

# 1. Đọc dữ liệu
df = pd.read_csv("weather_air.csv")
cols = ["date", "district", "temp_max_c", "humidity_pct", "rainfall_mm", "uv_level"]

st.markdown("### 1. Bảng dữ liệu các cột chính")
st.dataframe(df[cols], use_container_width=True)

# 2. Thống kê mô tả các biến định lượng
st.markdown("### 2. Thống kê mô tả các biến định lượng")
num_cols = ["temp_max_c", "humidity_pct", "rainfall_mm", "aqi_index"]
st.dataframe(df[num_cols].describe(), use_container_width=True)

# Hệ số tương quan giữa lượng mưa và chỉ số AQI
corr_rain_aqi = round(df["rainfall_mm"].corr(df["aqi_index"]), 3)
st.metric("Hệ số tương quan giữa lượng mưa (mm) và AQI", corr_rain_aqi)

# Nhóm theo mức độ UV (biến định tính thứ tự)
st.markdown("### 3. Nhiệt độ cao nhất trung bình (°C) theo mức độ UV")
uv_order = ["Thấp", "Trung bình", "Cao", "Rất cao"]
temp_by_uv = df.groupby("uv_level")["temp_max_c"].mean().reindex(uv_order).dropna().round(2)
st.dataframe(temp_by_uv.rename("temp_max_c_mean"), use_container_width=True)

# 4. Lọc các khu vực có mức độ tia UV "Cao"
st.markdown("### 4. Danh sách khu vực có mức độ tia UV 'Cao'")
uv_cao = df[df["uv_level"] == "Cao"]
st.write(f"Số lượng khu vực có mức độ tia UV 'Cao': **{len(uv_cao)}**")
st.dataframe(uv_cao, use_container_width=True)