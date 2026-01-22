import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from PIL import Image
import os
from pathlib import Path

# Load mô hình đã train
print("Loading trained model...")
model = keras.models.load_model('digit_recognition_model.h5')
print("✓ Model loaded successfully!")

def preprocess_image(image_path):
    """
    Tiền xử lý hình ảnh để dự đoán
    - Load hình ảnh
    - Convert to grayscale
    - Resize to 28x28
    - Normalize pixel values [0, 1]
    """
    # Load hình ảnh
    img = Image.open(image_path)
    
    # Convert to grayscale nếu chưa
    if img.mode != 'L':
        img = img.convert('L')
    
    # Resize to 28x28
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    
    # Convert to numpy array
    img_array = np.array(img, dtype='float32')
    
    # Normalize [0, 255] -> [0, 1]
    img_array = img_array / 255.0
    
    # Reshape to (1, 28, 28, 1) for model input
    img_array = img_array.reshape(1, 28, 28, 1)
    
    return img_array, np.array(img)

def predict_digit(image_path):
    """
    Dự đoán chữ số từ hình ảnh
    Trả về: chữ số dự đoán, xác suất, tất cả xác suất từng class
    """
    # Tiền xử lý hình ảnh
    img_processed, img_original = preprocess_image(image_path)
    
    # Dự đoán
    predictions = model.predict(img_processed, verbose=0)
    predicted_digit = np.argmax(predictions[0])
    confidence = predictions[0][predicted_digit]
    
    return predicted_digit, confidence, predictions[0], img_original, img_processed

def visualize_prediction(image_path, output_file=None):
    """
    Vẽ hình ảnh, dự đoán và xác suất từng class
    """
    predicted_digit, confidence, all_probs, img_original, img_processed = predict_digit(image_path)
    
    # Tạo figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Hiển thị hình ảnh gốc
    axes[0].imshow(img_original, cmap='gray')
    axes[0].set_title(f'Input Image\nPredicted: {predicted_digit} (Confidence: {confidence:.2%})', 
                      fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Hiển thị xác suất từng class
    digits = np.arange(10)
    colors = ['red' if i != predicted_digit else 'green' for i in range(10)]
    axes[1].bar(digits, all_probs, color=colors, alpha=0.7)
    axes[1].set_xlabel('Digit Class', fontsize=11)
    axes[1].set_ylabel('Probability', fontsize=11)
    axes[1].set_title('Prediction Probabilities', fontsize=12, fontweight='bold')
    axes[1].set_xticks(digits)
    axes[1].grid(axis='y', alpha=0.3)
    
    # Thêm giá trị xác suất trên các cột
    for i, prob in enumerate(all_probs):
        axes[1].text(i, prob + 0.01, f'{prob:.3f}', ha='center', fontsize=9)
    
    plt.tight_layout()
    
    # Lưu hoặc hiển thị
    if output_file:
        plt.savefig(output_file, dpi=100, bbox_inches='tight')
        print(f"✓ Prediction saved: {output_file}")
    
    return predicted_digit, confidence, all_probs

def batch_predict(folder_path):
    """
    Dự đoán cho tất cả hình ảnh trong một thư mục
    """
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff'}
    image_files = [f for f in os.listdir(folder_path) 
                   if Path(f).suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"❌ No image files found in {folder_path}")
        return
    
    print(f"\nFound {len(image_files)} image(s) to process...\n")
    
    results = []
    for img_file in image_files:
        img_path = os.path.join(folder_path, img_file)
        try:
            predicted_digit, confidence, all_probs = visualize_prediction(img_path)
            results.append({
                'file': img_file,
                'prediction': predicted_digit,
                'confidence': confidence
            })
            print(f"✓ {img_file:30} -> Predicted: {predicted_digit} (Confidence: {confidence:.2%})")
        except Exception as e:
            print(f"❌ {img_file:30} -> Error: {str(e)}")
    
    return results

def main():
    """
    Menu chính ứng dụng
    """
    print("\n" + "="*70)
    print("HANDWRITTEN DIGIT RECOGNITION APPLICATION")
    print("="*70)
    
    while True:
        print("\nChọn chức năng:")
        print("1. Dự đoán chữ số từ một hình ảnh")
        print("2. Dự đoán từ thư mục chứa nhiều hình ảnh")
        print("3. Thoát")
        
        choice = input("\nNhập lựa chọn (1/2/3): ").strip()
        
        if choice == '1':
            print("\n" + "-"*70)
            image_path = input("Nhập đường dẫn hình ảnh (ví dụ: image.png): ").strip()
            
            if not os.path.exists(image_path):
                print(f"❌ File không tồn tại: {image_path}")
                continue
            
            try:
                predicted_digit, confidence, all_probs = visualize_prediction(image_path)
                
                print("\n" + "="*70)
                print("KẾT QUẢ DỰ ĐOÁN:")
                print("="*70)
                print(f"Chữ số dự đoán: {predicted_digit}")
                print(f"Độ tin cậy: {confidence:.4f} ({confidence*100:.2f}%)")
                print("\nXác suất từng class:")
                print("-"*70)
                for i, prob in enumerate(all_probs):
                    bar = "█" * int(prob * 50)
                    print(f"  {i}: {bar} {prob:.4f}")
                print("="*70)
                
                # Lưu hình ảnh kết quả
                output_name = f"prediction_{predicted_digit}_{int(confidence*100)}.png"
                visualize_prediction(image_path, output_name)
                
            except Exception as e:
                print(f"❌ Lỗi: {str(e)}")
        
        elif choice == '2':
            print("\n" + "-"*70)
            folder_path = input("Nhập đường dẫn thư mục: ").strip()
            
            if not os.path.isdir(folder_path):
                print(f"❌ Thư mục không tồn tại: {folder_path}")
                continue
            
            results = batch_predict(folder_path)
            
            if results:
                print("\n" + "="*70)
                print("TÓM TẮT KẾT QUẢ:")
                print("="*70)
                correct = sum(1 for r in results if True)  # Tất cả được xử lý
                print(f"Tổng hình ảnh: {len(results)}")
                print("="*70)
        
        elif choice == '3':
            print("\n✓ Thoát ứng dụng. Cảm ơn!")
            break
        
        else:
            print("❌ Lựa chọn không hợp lệ. Vui lòng chọn 1, 2 hoặc 3.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n✓ Ứng dụng đã dừng.")
    except Exception as e:
        print(f"\n❌ Lỗi không mong muốn: {str(e)}")
