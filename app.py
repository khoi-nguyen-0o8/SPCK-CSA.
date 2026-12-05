import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Phân Tích Thời Tiết & AQI", layout="wide")

st.title("🌤️ Phân Tích Dữ Liệu Thời Tiết & Chất Lượng Không Khí")
st.subheader("Trực quan hóa dữ liệu thời tiết, chỉ số AQI và mô hình hồi quy tuyến tính")

# 1. Đọc dữ liệu
df = pd.read_csv("weather_air.csv")
uv_order = ["Thấp", "Trung bình", "Cao", "Rất cao"]

# Các chỉ số tổng quan
corr_rain_aqi = round(df["rainfall_mm"].corr(df["aqi_index"]), 3)
uv_cao = df[df["uv_level"] == "Cao"]

# Huấn luyện mô hình hồi quy tuyến tính: Lượng mưa -> AQI
X = df[["rainfall_mm"]]
y = df[["aqi_index"]]

full_model = LinearRegression().fit(X, y)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
train_model = LinearRegression().fit(X_train, y_train)
y_pred = train_model.predict(X_test)
r2 = r2_score(y_test, y_pred)

col_m1, col_m2, col_m3 = st.columns(3)
col_m1.metric("Hệ số tương quan lượng mưa (mm) & AQI", corr_rain_aqi)
col_m2.metric("Số bản ghi có mức tia UV 'Cao'", len(uv_cao))
col_m3.metric("Độ chính xác hồi quy (R² trên tập Test)", round(r2, 3))

# Hàng 1: Nhiệt độ TB theo mức UV + Tương quan Lượng mưa & AQI
st.markdown("### 1. Nhiệt độ cao nhất trung bình theo mức UV & Tương quan Lượng mưa - AQI")
c1, c2 = st.columns(2)

with c1:
    temp_by_uv = df.groupby("uv_level")["temp_max_c"].mean().reindex(uv_order).dropna()
    fig1, ax1 = plt.subplots(figsize=(6.4, 4.8))
    ax1.bar(temp_by_uv.index, temp_by_uv.values)
    ax1.set_title("Nhiệt độ cao nhất trung bình (°C) theo mức UV")
    ax1.set_xlabel("Mức độ tia UV")
    ax1.set_ylabel("Nhiệt độ trung bình (°C)")
    plt.tight_layout()
    st.pyplot(fig1)
    st.caption(
        "Chú thích: Biểu đồ cột so sánh nhiệt độ cao nhất trung bình (°C) qua các mức UV "
        "(Thấp, Trung bình, Cao, Rất cao) để thấy xu hướng nền nhiệt khi cường độ tia UV tăng."
    )

with c2:
    fig2, ax2 = plt.subplots(figsize=(6.4, 4.8))
    ax2.scatter(df["rainfall_mm"], df["aqi_index"], label="Data")
    x_line = np.linspace(df["rainfall_mm"].min(), df["rainfall_mm"].max(), 100).reshape(-1, 1)
    y_line = full_model.intercept_[0] + full_model.coef_[0][0] * x_line
    ax2.plot(x_line, y_line, color="red", label="Best fit line")
    ax2.set_title("Tương quan giữa lượng mưa (mm) và chỉ số AQI")
    ax2.set_xlabel("Lượng mưa (mm)")
    ax2.set_ylabel("Chỉ số AQI")
    ax2.legend()
    plt.tight_layout()
    st.pyplot(fig2)
    st.caption(
        f"Chú thích: Biểu đồ phân tán kết hợp đường hồi quy (r = {corr_rain_aqi}) cho thấy "
        "lượng mưa càng lớn thì chỉ số AQI có xu hướng giảm (không khí ít ô nhiễm hơn)."
    )

# Hàng 2: Nhiệt độ theo khu vực + Số lượng bản ghi theo mức UV (Dữ liệu định tính)
st.markdown("### 2. Nhiệt độ cao nhất theo khu vực & Phân bố số lượng theo mức UV (Định tính)")
c3, c4 = st.columns(2)

with c3:
    df_sorted = df.sort_values("temp_max_c", ascending=True)
    fig3, ax3 = plt.subplots(figsize=(6.4, 4.8))
    ax3.barh(df_sorted["district"], df_sorted["temp_max_c"])
    ax3.set_title("Nhiệt độ cao nhất (°C) theo từng khu vực")
    ax3.set_xlabel("Nhiệt độ cao nhất (°C)")
    ax3.set_ylabel("Khu vực")
    ax3.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    st.pyplot(fig3)
    st.caption(
        "Chú thích: Biểu đồ thanh ngang xếp thứ tự từ thấp đến cao giúp đối chiếu nhanh "
        "nhiệt độ cao nhất giữa các khu vực trong tập dữ liệu."
    )

with c4:
    uv_counts = df["uv_level"].value_counts().reindex(uv_order).dropna()
    fig4, ax4 = plt.subplots(figsize=(6.4, 4.8))
    bars4 = ax4.bar(uv_counts.index, uv_counts.values, color="#4A90E2")
    ax4.set_title("Số lượng bản ghi theo từng mức độ tia UV")
    ax4.set_xlabel("Mức độ tia UV")
    ax4.set_ylabel("Số lượng bản ghi")
    ax4.bar_label(bars4, padding=3)
    plt.tight_layout()
    st.pyplot(fig4)
    st.caption(
        f"Chú thích: Biểu đồ định tính thể hiện tần suất xuất hiện của từng mức UV, trong đó mức 'Cao' "
        f"có {len(uv_cao)} bản ghi."
    )

# Hàng 3: Hai biểu đồ hồi quy tuyến tính (Train/Test + Actual vs Predicted) - Dữ liệu định lượng
st.markdown("### 3. Mô hình hồi quy tuyến tính (Định lượng): Lượng mưa (mm) vs. Chỉ số AQI")
c5, c6 = st.columns(2)

with c5:
    fig5, ax5 = plt.subplots(figsize=(6.4, 4.8))
    ax5.scatter(X_train, y_train, label="Train Data")
    ax5.scatter(X_test, y_test, color="orange", label="Test Data")

    x_grid = np.linspace(X["rainfall_mm"].min(), X["rainfall_mm"].max(), 100).reshape(-1, 1)
    y_full_line = full_model.intercept_[0] + full_model.coef_[0][0] * x_grid
    y_train_line = train_model.intercept_[0] + train_model.coef_[0][0] * x_grid

    ax5.plot(x_grid, y_full_line, color="red", label="Best fit line (Full)")
    ax5.plot(x_grid, y_train_line, color="green", label="New best fit line (Train)")
    ax5.set_title("Rainfall (mm) vs. AQI Index")
    ax5.set_xlabel("Rainfall (mm)")
    ax5.set_ylabel("AQI Index")
    ax5.legend()
    plt.tight_layout()
    st.pyplot(fig5)
    st.caption(
        f"Chú thích: Phân tách tập huấn luyện (n={len(X_train)}) và tập kiểm thử "
        f"(n={len(X_test)}), đồng thời so sánh đường hồi quy toàn bộ dữ liệu (Full) "
        "với đường hồi quy trên tập huấn luyện (Train)."
    )

with c6:
    fig6, ax6 = plt.subplots(figsize=(6.4, 4.8))
    ax6.scatter(y_test, y_pred, color="#2E8B57", label="Test Predictions")
    min_val = min(float(y_test.values.min()), float(y_pred.min()))
    max_val = max(float(y_test.values.max()), float(y_pred.max()))
    ax6.plot([min_val, max_val], [min_val, max_val], color="red", linestyle="--", label="Ideal (y = y_pred)")
    ax6.set_title(f"Test Set: Actual vs. Predicted (R² = {r2:.3f})")
    ax6.set_xlabel("Actual AQI Index")
    ax6.set_ylabel("Predicted AQI Index")
    ax6.legend()
    plt.tight_layout()
    st.pyplot(fig6)
    st.caption(
        f"Chú thích: So sánh chỉ số AQI thực tế (Actual) và giá trị mô hình dự đoán "
        f"(Predicted) trên tập kiểm thử (R² = {r2:.3f}) so với đường chuẩn lý tưởng y = y_pred."
    )