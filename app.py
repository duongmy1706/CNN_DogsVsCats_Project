import streamlit as st
import os
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import load_model
from PIL import Image

# 1. TIÊU ĐỀ ỨNG DỤNG
st.title("🐶🐱 Phân loại Chó và Mèo bằng CNN")
st.write("Tải lên **một hoặc nhiều ảnh** để mô hình phân loại ra **Chó (🐶)** hoặc **Mèo (🐱)**")

# 2. TẢI MÔ HÌNH
MODEL_PATH = "my_model.h5"
if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)
    st.success("✅ Đã tải mô hình thành công.")
else:
    st.error("❌ Không tìm thấy file `my_model.h5`. Hãy chắc rằng file nằm cùng thư mục với `app_streamlit.py`.")
    st.stop()

# 3. HÀM DỰ ĐOÁN
def du_doan_anh(image_file):
    img = Image.open(image_file).convert("RGB")
    img = img.resize((150, 150))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    pred = model.predict(img_array, verbose=0)[0][0]
    label = 'Chó' if pred > 0.5 else 'Mèo'
    prob = pred if label == 'Chó' else 1 - pred
    return label, prob

# 4. GIAO DIỆN NGƯỜI DÙNG
uploaded_files = st.file_uploader(
    "📁 Chọn 1 hoặc nhiều ảnh để phân loại",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

# 5. ĐỌC labels.csv (nếu có)
labels_df = None
if os.path.exists("labels.csv"):
    try:
        labels_df = pd.read_csv("labels.csv")
        st.info("📄 Đã tìm thấy file labels.csv → sẽ hiển thị nhãn thật nếu khớp tên ảnh.")
    except Exception as e:
        st.warning(f"Lỗi khi đọc labels.csv: {e}")

# 6. DỰ ĐOÁN VÀ HIỂN THỊ
if uploaded_files:
    st.subheader("🔍 Kết quả dự đoán:")

    results = []

    for file in uploaded_files:
        label_pred, prob = du_doan_anh(file)
        file_name = file.name

        nhan_that = None
        if labels_df is not None and "filename" in labels_df.columns and "label" in labels_df.columns:
            match = labels_df[labels_df["filename"] == file_name]
            if not match.empty:
                nhan_that = match["label"].values[0]

        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(file, caption=file_name, use_container_width=True)
        with col2:
            st.write(f"**Kết quả dự đoán:** {label_pred}")
            st.write(f"**Xác suất:** {prob*100:.2f}%")
            if nhan_that:
                st.write(f"**Nhãn thật:** {nhan_that}")
                dung_sai = "✅ Đúng" if nhan_that == label_pred else "❌ Sai"
                st.write(f"**Kết luận:** {dung_sai}")

        results.append({
            "tên ảnh": file_name,
            "kết quả dự đoán": label_pred,
            "xác suất (%)": round(prob * 100, 2),
            "nhãn thật": nhan_that if nhan_that else "Không có"
        })

    # Lưu kết quả ra CSV
    df_ket_qua = pd.DataFrame(results)
    df_ket_qua.to_csv("ket_qua_du_doan.csv", index=False, encoding="utf-8")

    # Tính tỷ lệ đúng nếu có nhãn thật
    if labels_df is not None and "label" in labels_df.columns:
        df_valid = df_ket_qua[df_ket_qua["nhãn thật"] != "Không có"]
        if not df_valid.empty:
            so_dung = (df_valid["kết quả dự đoán"] == df_valid["nhãn thật"]).sum()
            tong = len(df_valid)
            acc = round((so_dung / tong) * 100, 2)
            st.subheader(f"🎯 Tỉ lệ dự đoán đúng: {acc}% ({so_dung}/{tong})")
