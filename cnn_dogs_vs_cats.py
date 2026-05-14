import os
import shutil
import random
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# ======================================================
# 1. KHAI BÁO ĐƯỜNG DẪN
# ======================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test1")
PREPARED_DIR = os.path.join(DATASET_DIR, "prepared_train")

# ======================================================
# 2. CHUẨN BỊ DỮ LIỆU
# ======================================================
if not os.path.exists(PREPARED_DIR):
    os.makedirs(os.path.join(PREPARED_DIR, 'cat'))
    os.makedirs(os.path.join(PREPARED_DIR, 'dog'))
    print("Đang sao chép dữ liệu gốc vào thư mục chuẩn bị...")
    for file in os.listdir(TRAIN_DIR):
        if file.startswith("cat"):
            shutil.copy(os.path.join(TRAIN_DIR, file), os.path.join(PREPARED_DIR, 'cat', file))
        elif file.startswith("dog"):
            shutil.copy(os.path.join(TRAIN_DIR, file), os.path.join(PREPARED_DIR, 'dog', file))
    print("✅ Dữ liệu đã được chuẩn bị xong.")

# ======================================================
# 3. TẠO DATA GENERATOR (Tăng cường dữ liệu)
# ======================================================
bo_tao_du_lieu = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

du_lieu_train = bo_tao_du_lieu.flow_from_directory(
    PREPARED_DIR,
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary',
    subset='training'
)

du_lieu_val = bo_tao_du_lieu.flow_from_directory(
    PREPARED_DIR,
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary',
    subset='validation'
)

# ======================================================
# 4. XÂY DỰNG MÔ HÌNH CNN NÂNG CẤP
# ======================================================
mo_hinh = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

mo_hinh.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

# ======================================================
# 5. HUẤN LUYỆN MÔ HÌNH
# ======================================================
callback = EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True)

lich_su = mo_hinh.fit(
    du_lieu_train,
    validation_data=du_lieu_val,
    epochs=2,
    callbacks=[callback],
    verbose=1
)

mo_hinh.save("my_model.h5")

# ======================================================
# 6. BIỂU ĐỒ KẾT QUẢ
# ======================================================
plt.figure(figsize=(8, 4))
plt.plot(lich_su.history['accuracy'], label='Train Accuracy')
plt.plot(lich_su.history['val_accuracy'], label='Validation Accuracy')
plt.title('Độ chính xác huấn luyện CNN (nâng cấp)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

# ======================================================
# 7. DỰ ĐOÁN ẢNH NGẪU NHIÊN
# ======================================================
def du_doan_anh(duong_dan_anh):
    anh = load_img(duong_dan_anh, target_size=(150, 150))
    anh_array = img_to_array(anh) / 255.0
    anh_array = np.expand_dims(anh_array, axis=0)
    du_doan = mo_hinh.predict(anh_array)
    return 'Chó' if du_doan[0][0] > 0.5 else 'Mèo'

danh_sach_anh_test = os.listdir(TEST_DIR)
ket_qua_du_doan = []

for ten_anh in random.sample(danh_sach_anh_test, 10):
    duong_dan = os.path.join(TEST_DIR, ten_anh)
    ket_qua = du_doan_anh(duong_dan)
    ket_qua_du_doan.append({'tên ảnh': ten_anh, 'kết quả dự đoán': ket_qua})
    print(f"{ten_anh}: {ket_qua}")

df = pd.DataFrame(ket_qua_du_doan)

# Ghép nhãn thật để so sánh
labels = pd.read_csv("labels.csv")
merged = pd.merge(df, labels, left_on="tên ảnh", right_on="filename", how="left")
merged.rename(columns={"label": "nhãn thật"}, inplace=True)

# Lưu kết quả
merged.to_csv("ket_qua_du_doan.csv", index=False, encoding='utf-8')
print("\n✅ Đã lưu kết quả dự đoán vào file: ket_qua_du_doan.csv")

# ======================================================
# 8. TÍNH TỈ LỆ ĐÚNG / SAI LỆCH (nếu có labels.csv)
# ======================================================
# ======================================================
# 7. GHÉP NHÃN THẬT & LƯU KẾT QUẢ
# ======================================================
if os.path.exists("labels.csv"):
    labels = pd.read_csv("labels.csv")
    merged = pd.merge(df, labels, left_on="tên ảnh", right_on="filename", how="left")
    merged.rename(columns={"label": "nhãn thật"}, inplace=True)

    # Lưu file CSV
    merged.to_csv("ket_qua_du_doan.csv", index=False, encoding='utf-8')

    # Tính tỉ lệ đúng / sai
    merged = merged.dropna(subset=["nhãn thật"])  # Bỏ hàng không có nhãn thật
    so_dung = (merged["kết quả dự đoán"] == merged["nhãn thật"]).sum()
    tong = len(merged)
    ty_le_dung = round((so_dung / tong) * 100, 2)
    ty_le_sai = round(100 - ty_le_dung, 2)

    print("\n================ KẾT QUẢ DỰ ĐOÁN ================")
    print(f"Tổng ảnh kiểm tra: {tong}")
    print(f"Số ảnh dự đoán đúng: {so_dung}")
    print(f"Tỉ lệ đúng: {ty_le_dung}%")
    print(f"Sai lệch: {ty_le_sai}%")
    print("===============================================")

else:
    print("\n⚠️ Không có labels.csv → bỏ qua phần tính tỉ lệ.")
    df.to_csv("ket_qua_du_doan.csv", index=False, encoding='utf-8')
    print("✅ Đã lưu file ket_qua_du_doan.csv (không có nhãn thật).")
