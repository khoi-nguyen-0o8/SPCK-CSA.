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
    fig1, ax1 = plt.subplots(figsize=(6.5, 4.2))
    bars = ax1.bar(
        temp_by_uv.index,
        temp_by_uv.values,
        color=["#4da6ff", "#ffd166", "#f77f00", "#d62828"],
        edgecolor="black",
        alpha=0.85,
    )
    ax1.set_title("Nhiệt độ cao nhất trung bình (°C) theo mức UV")
    ax1.set_xlabel("Mức độ tia UV")
    ax1.set_ylabel("Nhiệt độ trung bình (°C)")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    for bar in bars:
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.15,
            f"{bar.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    st.pyplot(fig1)
    st.caption(
        "Chú thích: Biểu đồ cột so sánh nhiệt độ cao nhất trung bình (°C) qua các mức UV "
        "(Thấp, Trung bình, Cao, Rất cao) để thấy xu hướng nền nhiệt khi cường độ tia UV tăng."
    )

with c2:
    fig2, ax2 = plt.subplots(figsize=(6.5, 4.2))
    ax2.scatter(
        df["rainfall_mm"],
        df["aqi_index"],
        color="teal",
        edgecolor="black",
        alpha=0.8,
        label="Điểm quan sát",
    )
    m, b = np.polyfit(df["rainfall_mm"], df["aqi_index"], 1)
    x_line = np.linspace(df["rainfall_mm"].min(), df["rainfall_mm"].max(), 100)
    ax2.plot(
        x_line,
        m * x_line + b,
        color="crimson",
        linestyle="--",
        linewidth=2,
        label=f"Đường xu hướng (r = {corr_rain_aqi})",
    )
    ax2.set_title("Tương quan giữa lượng mưa (mm) và chỉ số AQI")
    ax2.set_xlabel("Lượng mưa (mm)")
    ax2.set_ylabel("Chỉ số AQI")
    ax2.legend()
    ax2.grid(True, linestyle=":", alpha=0.6)
    st.pyplot(fig2)
    st.caption(
        f"Chú thích: Biểu đồ phân tán kết hợp đường xu hướng (r = {corr_rain_aqi}) cho thấy "
        "lượng mưa càng lớn thì chỉ số AQI có xu hướng giảm (không khí ít ô nhiễm hơn)."
    )

# Hàng 2: Nhiệt độ theo khu vực + Số lượng bản ghi theo mức UV
st.markdown("### 2. Nhiệt độ cao nhất theo khu vực & Phân bố số lượng theo mức UV")
c3, c4 = st.columns(2)

with c3:
    df_sorted = df.sort_values("temp_max_c", ascending=True)
    fig3, ax3 = plt.subplots(figsize=(6.5, 5.2))
    ax3.barh(
        df_sorted["district"],
        df_sorted["temp_max_c"],
        color="coral",
        edgecolor="black",
        alpha=0.85,
    )
    ax3.set_title("Nhiệt độ cao nhất (°C) theo từng khu vực")
    ax3.set_xlabel("Nhiệt độ cao nhất (°C)")
    ax3.set_ylabel("Khu vực")
    ax3.tick_params(axis="y", labelsize=8)
    ax3.grid(axis="x", linestyle=":", alpha=0.6)
    st.pyplot(fig3)
    st.caption(
        "Chú thích: Biểu đồ thanh ngang xếp thứ tự từ thấp đến cao giúp đối chiếu nhanh "
        "nhiệt độ cao nhất giữa các khu vực trong tập dữ liệu."
    )

with c4:
    uv_counts = df["uv_level"].value_counts().reindex(uv_order).dropna()
    fig4, ax4 = plt.subplots(figsize=(6.5, 5.2))
    bars = ax4.bar(
        uv_counts.index,
        uv_counts.values,
        color="#5e60ce",
        edgecolor="black",
        alpha=0.85,
    )
    ax4.set_title("Số lượng bản ghi theo từng mức độ tia UV")
    ax4.set_xlabel("Mức độ tia UV")
    ax4.set_ylabel("Số lượng bản ghi")
    ax4.grid(axis="y", linestyle=":", alpha=0.6)
    for bar in bars:
        ax4.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.15,
            f"{int(bar.get_height())}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    st.pyplot(fig4)
    st.caption(
        f"Chú thích: Biểu đồ thể hiện tần suất xuất hiện của từng mức UV, trong đó mức 'Cao' "
        f"có {len(uv_cao)} bản ghi."
    )

# Hàng 3: Hai biểu đồ hồi quy tuyến tính (Train/Test + Actual vs Predicted)
st.markdown("### 3. Mô hình hồi quy tuyến tính: Lượng mưa (mm) vs. Chỉ số AQI")
c5, c6 = st.columns(2)

with c5:
    fig5, ax5 = plt.subplots(figsize=(6.5, 4.5))
    ax5.scatter(
        X_train,
        y_train,
        alpha=0.75,
        label=f"Train Data (n={len(X_train)})",
    )
    ax5.scatter(
        X_test,
        y_test,
        color="orange",
        edgecolor="black",
        s=65,
        zorder=4,
        label=f"Test Data (n={len(X_test)})",
    )

    x_grid = pd.DataFrame(
        {"rainfall_mm": np.linspace(X["rainfall_mm"].min(), X["rainfall_mm"].max(), 100)}
    )
    ax5.plot(
        x_grid["rainfall_mm"],
        full_model.predict(x_grid),
        color="red",
        linewidth=2,
        label="Full Fit",
    )
    ax5.plot(
        x_grid["rainfall_mm"],
        train_model.predict(x_grid),
        color="green",
        linestyle="--",
        linewidth=2,
        label="Train Fit",
    )

    ax5.set_title("Rainfall (mm) vs. AQI Index")
    ax5.set_xlabel("Rainfall (mm)")
    ax5.set_ylabel("AQI Index")
    ax5.legend()
    ax5.grid(True, linestyle=":", alpha=0.6)
    st.pyplot(fig5)
    st.caption(
        f"Chú thích: Phân tách tập huấn luyện (n={len(X_train)}) và tập kiểm thử "
        f"(n={len(X_test)}), đồng thời so sánh đường hồi quy toàn bộ dữ liệu (Full Fit) "
        "với đường hồi quy trên tập huấn luyện (Train Fit)."
    )

with c6:
    fig6, ax6 = plt.subplots(figsize=(6.5, 4.5))
    ax6.scatter(
        y_test,
        y_pred,
        color="royalblue",
        edgecolor="black",
        s=65,
        label="Test Predictions",
    )
    min_val = min(y_test.values.min(), y_pred.min())
    max_val = max(y_test.values.max(), y_pred.max())
    ax6.plot(
        [min_val, max_val],
        [min_val, max_val],
        color="red",
        linestyle="--",
        linewidth=1.8,
        label="Ideal (y = y_pred)",
    )

    ax6.set_title(f"Test Set: Actual vs. Predicted (R² = {r2:.3f})")
    ax6.set_xlabel("Actual AQI Index")
    ax6.set_ylabel("Predicted AQI Index")
    ax6.legend()
    ax6.grid(True, linestyle=":", alpha=0.6)
    st.pyplot(fig6)
    st.caption(
        f"Chú thích: So sánh chỉ số AQI thực tế (Actual) và giá trị mô hình dự đoán "
        f"(Predicted) trên tập kiểm thử (R² = {r2:.3f}) so với đường chuẩn lý tưởng y = y_pred."
    )