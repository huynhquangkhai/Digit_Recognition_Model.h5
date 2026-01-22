import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
import psutil
import os

# Hàm hiển thị các tiến trình đang chạy
def show_running_processes():
    print("\n" + "="*60)
    print("CÁC TIẾN TRÌNH ĐANG CHẠY (Running Processes)")
    print("="*60)
    current_process = psutil.Process(os.getpid())
    print(f"Process hiện tại: {current_process.name()} (PID: {current_process.pid})")
    print(f"Memory: {current_process.memory_info().rss / 1024 / 1024:.2f} MB")
    print(f"CPU: {current_process.cpu_percent(interval=0.1):.2f}%")
    print("\nCác tiến trình Python đang chạy:")
    print("-"*60)
    for proc in psutil.process_iter(['pid', 'name', 'memory_percent']):
        try:
            if 'python' in proc.info['name'].lower():
                print(f"  {proc.info['name']:20} | PID: {proc.info['pid']:6} | Memory: {proc.info['memory_percent']:6.2f}%")
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    print("="*60 + "\n")

# Load the MNIST dataset from Keras
# This dataset is already split into training (60k) and test (10k) sets.
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
# Check data dimensions
#Xử lý dữ liệu trước khi đưa vào mô hình CNN
# 1. Chuẩn hóa (Normalization): Đưa giá trị pixel từ [0, 255] về [0, 1]
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# 2. Reshape: CNN yêu cầu đầu vào 3 chiều (Height, Width, Channel)
# Ảnh xám nên channel = 1
x_train = np.expand_dims(x_train, -1) # Kích thước thành (60000, 28, 28, 1)
x_test = np.expand_dims(x_test, -1)   # Kích thước thành (10000, 28, 28, 1)

# 3. One-hot Encoding cho nhãn (Label)
# Ví dụ: số 5 -> [0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
num_classes = 10
y_train_cat = keras.utils.to_categorical(y_train, num_classes)
y_test_cat = keras.utils.to_categorical(y_test, num_classes)
#Thiết ket mô hình CNN
model = keras.Sequential([
    # Input Layer
    keras.Input(shape=(28, 28, 1)),
    
    # Conv Block 1: Trích xuất đặc trưng cơ bản
    layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),
    
    # Conv Block 2: Trích xuất đặc trưng phức tạp hơn
    layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),
    
    # Flatten: Duỗi phẳng dữ liệu để đưa vào lớp Dense
    layers.Flatten(),
    
    # Dense Layer: Lớp ẩn (Hidden layer)
    layers.Dropout(0.5), # Dropout giúp giảm Overfitting
    layers.Dense(128, activation="relu"),
    
    # Output Layer: 10 neurons tương ứng 10 chữ số, dùng Softmax để phân loại
    layers.Dense(num_classes, activation="softmax")
])

# Hiển thị tóm tắt kiến trúc mô hình
model.summary()

# Hiển thị các tiến trình trước khi huấn luyện
show_running_processes()

#huấn luyện mô hình
# Cấu hình huấn luyện
batch_size = 128
epochs = 10 # Số lần học lại toàn bộ dữ liệu

model.compile(loss="categorical_crossentropy",
              optimizer="adam",
              metrics=["accuracy"])
# Bắt đầu Train
history = model.fit(x_train, y_train_cat, 
                    batch_size=batch_size, 
                    epochs=epochs, 
                    validation_split=0.1) # Dùng 10% tập train để kiểm tra (Validation)

# Hiển thị các tiến trình sau khi huấn luyện
show_running_processes()

# Lưu mô hình đã train
model.save('digit_recognition_model.h5')
print("✓ Mô hình đã được lưu: digit_recognition_model.h5\n")

# --- VẼ BIỂU ĐỒ (Bắt buộc cho báo cáo) ---
def plot_history(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))
    plt.figure(figsize=(12, 4))
        # Biểu đồ Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')
    # Biểu đồ Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    plt.savefig('training_history.png', dpi=100, bbox_inches='tight')
    print("✓ Biểu đồ training history đã lưu: training_history.png")
    plt.close()
plot_history(history)
#Đánh giá mô hình trên tập Test
# Dự đoán trên tập Test
y_pred_prob = model.predict(x_test)
y_pred_classes = np.argmax(y_pred_prob, axis=1) # Chuyển từ xác suất về nhãn số (0-9)
# 1. Confusion Matrix (Ma trận nhầm lẫn)
cm = confusion_matrix(y_test, y_pred_classes)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('Nhãn thực tế (True Label)')
plt.xlabel('Nhãn dự đoán (Predicted Label)')
plt.savefig('confusion_matrix.png', dpi=100, bbox_inches='tight')
print("✓ Confusion Matrix đã lưu: confusion_matrix.png")
plt.close()

# 2. Tính Precision, Recall, F1-Score cho từng class
precision, recall, f1, support = precision_recall_fscore_support(y_test, y_pred_classes, average=None)

# Vẽ biểu đồ Precision, Recall, F1-Score
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(num_classes)
width = 0.25

bars1 = ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
bars2 = ax.bar(x, recall, width, label='Recall', alpha=0.8)
bars3 = ax.bar(x + width, f1, width, label='F1-Score', alpha=0.8)

ax.set_xlabel('Digit Class', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Precision, Recall, and F1-Score by Digit Class', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([str(i) for i in range(num_classes)])
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('precision_recall_f1.png', dpi=100, bbox_inches='tight')
print("✓ Biểu đồ Precision, Recall, F1-Score đã lưu: precision_recall_f1.png")
plt.close()

# 3. Hiển thị các giá trị trung bình
precision_avg = np.mean(precision)
recall_avg = np.mean(recall)
f1_avg = np.mean(f1)

print("\n" + "="*60)
print("TỔNG HỢP PRECISION, RECALL, F1-SCORE")
print("="*60)
print(f"Precision (trung bình):  {precision_avg:.4f}")
print(f"Recall (trung bình):     {recall_avg:.4f}")
print(f"F1-Score (trung bình):   {f1_avg:.4f}")
print("="*60)

print("\nCHI TIẾT TỪNG CLASS:")
print("-"*60)
print(f"{'Class':<8} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
print("-"*60)
for i in range(num_classes):
    print(f"{i:<8} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1[i]:<12.4f}")
print("-"*60)

# 4. Báo cáo chi tiết (Precision, Recall, F1-Score)
print("\nBÁO CÁO PHÂN LOẠI CHI TIẾT:\n")
print(classification_report(y_test, y_pred_classes))