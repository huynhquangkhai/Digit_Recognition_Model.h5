import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from PIL import Image
import os
from pathlib import Path
import sys

def check_model_exists():
    """Kiểm tra mô hình đã được train chưa"""
    if not os.path.exists('digit_recognition_model.h5'):
        print("❌ ERROR: Mô hình chưa được train!")
        print("   Vui lòng chạy 'Handwritten Digit Recognition.py' trước")
        sys.exit(1)

def preprocess_image(image_path):
    """Tiền xử lý hình ảnh"""
    img = Image.open(image_path)
    if img.mode != 'L':
        img = img.convert('L')
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    img_array = np.array(img, dtype='float32') / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)
    return img_array, np.array(img)

def predict_digit(image_path, model):
    """Dự đoán chữ số"""
    img_processed, img_original = preprocess_image(image_path)
    predictions = model.predict(img_processed, verbose=0)
    predicted_digit = np.argmax(predictions[0])
    confidence = predictions[0][predicted_digit]
    return predicted_digit, confidence, predictions[0], img_original

def visualize_single(image_path, model, output_file=None):
    """Vẽ kết quả dự đoán"""
    predicted_digit, confidence, all_probs, img_original = predict_digit(image_path, model)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Hình ảnh
    axes[0].imshow(img_original, cmap='gray')
    axes[0].set_title(f'Input Image\nPredicted: {predicted_digit} (Confidence: {confidence:.2%})', 
                      fontsize=12, fontweight='bold', color='green')
    axes[0].axis('off')
    
    # Xác suất
    digits = np.arange(10)
    colors = ['red' if i != predicted_digit else 'green' for i in range(10)]
    axes[1].bar(digits, all_probs, color=colors, alpha=0.7)
    axes[1].set_xlabel('Digit Class', fontsize=11)
    axes[1].set_ylabel('Probability', fontsize=11)
    axes[1].set_title('Prediction Probabilities', fontsize=12, fontweight='bold')
    axes[1].set_xticks(digits)
    axes[1].grid(axis='y', alpha=0.3)
    
    for i, prob in enumerate(all_probs):
        axes[1].text(i, prob + 0.01, f'{prob:.3f}', ha='center', fontsize=9)
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=100, bbox_inches='tight')
        print(f"  ✓ Saved: {output_file}")
    
    plt.close()
    return predicted_digit, confidence, all_probs

def batch_predict(folder_path, model):
    """Dự đoán batch"""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff'}
    image_files = [f for f in os.listdir(folder_path) 
                   if Path(f).suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"❌ Không tìm thấy hình ảnh trong: {folder_path}")
        return None
    
    print(f"\nFound {len(image_files)} image(s)\n")
    
    results = []
    for img_file in image_files:
        img_path = os.path.join(folder_path, img_file)
        try:
            predicted_digit, confidence, all_probs = visualize_single(img_path, model)
            results.append({'file': img_file, 'prediction': predicted_digit, 'confidence': confidence})
            print(f"  ✓ {img_file:30} -> {predicted_digit} (Confidence: {confidence:.2%})")
        except Exception as e:
            print(f"  ❌ {img_file:30} -> Error: {str(e)}")
    
    return results

def main():
    """Main"""
    print("\n" + "="*70)
    print("HANDWRITTEN DIGIT RECOGNITION - TEST APPLICATION")
    print("="*70)
    
    check_model_exists()
    
    print("\n📦 Loading model...")
    model = keras.models.load_model('digit_recognition_model.h5')
    print("✓ Model loaded!\n")
    
    while True:
        print("\n" + "-"*70)
        print("1. Test single image")
        print("2. Test batch (folder)")
        print("3. Exit")
        print("-"*70)
        
        choice = input("\nChoice (1/2/3): ").strip()
        
        if choice == '1':
            image_path = input("\nImage path: ").strip()
            
            if not os.path.exists(image_path):
                print(f"❌ File not found: {image_path}")
                continue
            
            try:
                predicted_digit, confidence, all_probs = visualize_single(image_path, model)
                
                print("\n" + "="*70)
                print("PREDICTION RESULT:")
                print("="*70)
                print(f"Predicted Digit: {predicted_digit}")
                print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
                print("\nProbabilities:")
                print("-"*70)
                for i, prob in enumerate(all_probs):
                    bar = "█" * int(prob * 40)
                    print(f"  {i}: {bar} {prob:.4f}")
                print("="*70)
                
                output_file = f"prediction_{predicted_digit}_{int(confidence*100)}.png"
                visualize_single(image_path, model, output_file)
                
            except Exception as e:
                print(f"❌ Error: {str(e)}")
        
        elif choice == '2':
            folder_path = input("\nFolder path: ").strip()
            
            if not os.path.isdir(folder_path):
                print(f"❌ Folder not found: {folder_path}")
                continue
            
            results = batch_predict(folder_path, model)
            
            if results:
                print("\n" + "="*70)
                print("BATCH RESULTS SUMMARY:")
                print("="*70)
                print(f"Total images processed: {len(results)}")
                print("="*70)
        
        elif choice == '3':
            print("\n✓ Goodbye!")
            break
        
        else:
            print("❌ Invalid choice!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n✓ App closed.")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
