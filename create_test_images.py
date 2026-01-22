import numpy as np
from PIL import Image, ImageDraw
import os
from pathlib import Path

print("\n" + "="*70)
print("IMAGE CREATION TOOL FOR TESTING")
print("="*70 + "\n")

os.makedirs('test_images', exist_ok=True)

# ============================================================================
# CÁCH 1: TẠO TỰ ĐỘNG TỪ MNIST (Đơn giản nhất)
# ============================================================================
def create_from_mnist():
    """
    Lấy hình ảnh random từ MNIST dataset
    Lợi ích: Nhanh, dễ, có nhiều ảnh
    """
    print("📥 Creating images from MNIST dataset...")
    from tensorflow import keras
    
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    # Lấy 10 ảnh random, mỗi chữ số 1 ảnh
    indices = {}
    for digit in range(10):
        idx = np.where(y_test == digit)[0][np.random.randint(0, np.sum(y_test == digit))]
        indices[digit] = idx
    
    for digit, idx in indices.items():
        img_data = x_test[idx]
        img_pil = Image.fromarray(img_data.astype('uint8'), mode='L')
        filename = f'test_images/mnist_{digit}_auto.png'
        img_pil.save(filename)
        print(f"  ✓ {filename} (Digit: {digit})")
    
    print("✓ Created 10 MNIST images\n")


# ============================================================================
# CÁCH 2: VẼ CHỮ SỐ TRẮNG TRÊN ĐEN (Tương tự MNIST format)
# ============================================================================
def create_drawn_digits():
    """
    Vẽ chữ số bằng PIL (khác nhau so với MNIST)
    Tốt để test khả năng tổng quát của mô hình
    """
    print("✏️  Creating hand-drawn style digits...")
    
    # Các kiểu vẽ khác nhau
    digits_styles = {
        0: "O",
        1: "I", 
        2: "Z",
        3: "E",
        4: "A",
        5: "S",
        6: "b",
        7: "T",
        8: "8",
        9: "g"
    }
    
    for digit, char in digits_styles.items():
        # Tạo ảnh 28x28 (như MNIST)
        img = Image.new('L', (28, 28), color=0)  # Nền đen
        draw = ImageDraw.Draw(img)
        
        # Vẽ chữ số (trắng)
        # Thử các font sizes khác nhau
        for font_size in [16, 18, 20]:
            try:
                from PIL import ImageFont
                # Dùng default font
                draw.text((5, 2), str(digit), fill=255, font=None)
                break
            except:
                pass
        
        # Vẽ bằng cách khác nếu không có font
        if font_size:
            draw.text((6, 4), str(digit), fill=255)
        
        filename = f'test_images/drawn_{digit}.png'
        img.save(filename)
        print(f"  ✓ {filename} (Hand-drawn style)")
    
    print("✓ Created 10 hand-drawn digits\n")


# ============================================================================
# CÁCH 3: TẠO ĐỀN ĐIỂM RÀ (Noise & Variations)
# ============================================================================
def create_noisy_images():
    """
    Tạo ảnh từ MNIST nhưng thêm nhiễu
    Để test độ robust của mô hình
    """
    print("🎲 Creating noisy/variant images...")
    from tensorflow import keras
    
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    # 3 ảnh mỗi chữ số: bình thường, nhiễu ít, nhiễu nhiều
    for digit in range(10):
        idx = np.where(y_test == digit)[0][np.random.randint(0, np.sum(y_test == digit))]
        original = x_test[idx].astype('float32')
        
        # 1. Bình thường
        img = Image.fromarray(original.astype('uint8'), mode='L')
        img.save(f'test_images/noise_{digit}_normal.png')
        
        # 2. Nhiễu ít
        noisy1 = np.clip(original + np.random.normal(0, 10, original.shape), 0, 255)
        img = Image.fromarray(noisy1.astype('uint8'), mode='L')
        img.save(f'test_images/noise_{digit}_light.png')
        
        # 3. Nhiễu nhiều
        noisy2 = np.clip(original + np.random.normal(0, 25, original.shape), 0, 255)
        img = Image.fromarray(noisy2.astype('uint8'), mode='L')
        img.save(f'test_images/noise_{digit}_heavy.png')
        
        print(f"  ✓ noise_{digit}_* (3 variants)")
    
    print("✓ Created 30 noisy/variant images\n")


# ============================================================================
# CÁCH 4: GỢI Ý DÙNG CÔNG CỤ NGOÀI
# ============================================================================
def print_other_methods():
    """Gợi ý các cách khác"""
    print("💡 OTHER WAYS TO CREATE TEST IMAGES:\n")
    
    print("1️⃣  Paint / Photoshop / GIMP:")
    print("   • Vẽ chữ số bằng tay")
    print("   • Resize thành 28x28 pixel")
    print("   • Convert sang grayscale (L mode)")
    print("   • Lưu thành PNG/JPG\n")
    
    print("2️⃣  Python + OpenCV (vẽ bằng mouse):")
    print("   • Chạy script vẽ tương tác")
    print("   • Vẽ trực tiếp bằng mouse")
    print("   • Tự động save thành 28x28\n")
    
    print("3️⃣  Tìm online:")
    print("   • Google Images: 'handwritten digits'")
    print("   • Lưu và resize về 28x28\n")
    
    print("4️⃣  Chụp hình thực tế:")
    print("   • Chụp chữ số viết tay bằng điện thoại")
    print("   • Crop và resize về 28x28 pixel\n")


# ============================================================================
# CÁCH 5: TẠO INTERACTIVE DRAWING APP
# ============================================================================
def create_drawing_app_script():
    """Tạo script để vẽ tương tác"""
    app_code = '''import cv2
import numpy as np
from PIL import Image

print("\\n" + "="*50)
print("INTERACTIVE DRAWING APP")
print("="*50)
print("\\nInstructions:")
print("  • Draw digit with LEFT MOUSE BUTTON")
print("  • Press SPACE to SAVE")
print("  • Press ESC to EXIT without saving")
print("\\n" + "="*50 + "\\n")

# Create canvas
canvas = np.zeros((280, 280, 3), dtype=np.uint8)
drawing = False
digit_num = input("Enter digit number (0-9): ")

def draw(event, x, y, flags, param):
    global drawing
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        cv2.circle(canvas, (x, y), 8, (255, 255, 255), -1)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False

cv2.namedWindow('Draw Digit')
cv2.setMouseCallback('Draw Digit', draw)

while True:
    cv2.imshow('Draw Digit', canvas)
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord(' '):  # SPACE - Save
        # Convert to grayscale and resize
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (28, 28))
        
        # Save
        filename = f'test_images/custom_{digit_num}_{np.random.randint(1000)}.png'
        cv2.imwrite(filename, resized)
        print(f"✓ Saved: {filename}")
        
        # Reset
        canvas = np.zeros((280, 280, 3), dtype=np.uint8)
        digit_num = input("Enter next digit (or q to quit): ")
        if digit_num.lower() == 'q':
            break
    
    elif key == 27:  # ESC - Exit
        break

cv2.destroyAllWindows()
print("Done!")
'''
    
    with open('interactive_draw.py', 'w') as f:
        f.write(app_code)
    print("✓ Created: interactive_draw.py\n")


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("Available options:\n")
    print("1. Create from MNIST (⭐ Recommended - Fastest)")
    print("2. Create hand-drawn style")
    print("3. Create noisy/variant images")
    print("4. Show other methods")
    print("5. Create interactive drawing app script")
    print("6. All of above")
    
    choice = input("\nSelect option (1-6): ").strip()
    
    if choice in ['1', '6']:
        create_from_mnist()
    
    if choice in ['2', '6']:
        create_drawn_digits()
    
    if choice in ['3', '6']:
        create_noisy_images()
    
    if choice in ['4', '6']:
        print_other_methods()
    
    if choice in ['5', '6']:
        print("📝 Creating interactive drawing app...")
        print("   (Requires: pip install opencv-python)\n")
        create_drawing_app_script()
        print("   Usage: python interactive_draw.py\n")
    
    # List all images
    print("="*70)
    print("TEST IMAGES IN FOLDER:")
    print("="*70)
    images = sorted([f for f in os.listdir('test_images') if f.endswith('.png')])
    for img in images:
        size = os.path.getsize(f'test_images/{img}') / 1024
        print(f"  • {img:40} ({size:.1f} KB)")
    
    print(f"\n✅ Total: {len(images)} images ready for testing")
    print(f"   Folder: test_images/")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
