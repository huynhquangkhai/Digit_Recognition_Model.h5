import numpy as np
from PIL import Image
from tensorflow import keras
import os

# Load test data từ MNIST
print("Loading MNIST test data...")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Lấy 5 hình ảnh test ngẫu nhiên để demo
indices = np.random.choice(len(x_test), 5, replace=False)

# Tạo thư mục nếu chưa có
os.makedirs('test_images', exist_ok=True)

# Lưu hình ảnh
for i, idx in enumerate(indices):
    img_data = x_test[idx]
    img_pil = Image.fromarray(img_data.astype('uint8'), mode='L')
    filename = f'test_images/digit_{y_test[idx]}_{i}.png'
    img_pil.save(filename)
    print(f"✓ Saved: {filename} (Actual digit: {y_test[idx]})")

print(f"\n✓ Created 5 test images in 'test_images' folder for demo")
print("Ready to test with digit_recognition_app.py!")
