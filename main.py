import librosa
import soundfile
import os, glob
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# 1. FIXED Feature Extraction with Padding/Trimming
def extract_feature(file_name, mfcc, chroma, mel):
    try:
        with soundfile.SoundFile(file_name) as sound_file:
            X = sound_file.read(dtype="float32")
            sample_rate = sound_file.samplerate
            
            # Skip very short files
            if len(X) < 2048: 
                return None
                
            result = np.array([])
            
            if mfcc:
                mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40).T, axis=0)
                result = np.hstack((result, mfccs))
                
            if chroma:
                stft = np.abs(librosa.stft(X))
                chroma_feat = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
                result = np.hstack((result, chroma_feat))
                
            if mel:
                mel_feat = np.mean(librosa.feature.melspectrogram(y=X, sr=sample_rate).T, axis=0)
                result = np.hstack((result, mel_feat))
            
            # CRITICAL FIX: Ensure feature length is always 180 (40 mfcc + 12 chroma + 128 mel)
            if len(result) != 180:
                return None
                
            return result
    except Exception:
        return None

# 2. Emotion Dictionary
emotions = {
  '01':'neutral', '02':'calm', '03':'happy', '04':'sad',
  '05':'angry', '06':'fearful', '07':'disgust', '08':'surprised'
}
observed_emotions = ['calm', 'happy', 'fearful', 'disgust']

# 3. Data Loader
def load_data(test_size=0.2):
    x, y = [], []
    files = glob.glob("Dataset/Actor_*/*.wav")
    
    print(f"Found {len(files)} files. Processing...")

    for file in files:
        file_name = os.path.basename(file)
        emotion_code = file_name.split("-")[2]
        emotion = emotions[emotion_code]
        
        if emotion not in observed_emotions:
            continue
        
        feature = extract_feature(file, mfcc=True, chroma=True, mel=True)
        if feature is not None:
            x.append(feature)
            y.append(emotion)
            
    return train_test_split(np.array(x), y, test_size=test_size, random_state=9)

# 4. Running the Project
if __name__ == "__main__":
    print("--- Project Started: Speech Emotion Recognition ---")
    
    try:
        x_train, x_test, y_train, y_test = load_data(test_size=0.25)
        
        print(f"Data ready. Training on {len(x_train)} samples.")
        
        model = MLPClassifier(alpha=0.01, batch_size=256, epsilon=1e-08, 
                              hidden_layer_sizes=(300,), learning_rate='adaptive', 
                              max_iter=500)
        
        print("Training Neural Network (MLP)...")
        model.fit(x_train, y_train)
        
        y_pred = model.predict(x_test)
        accuracy = accuracy_score(y_true=y_test, y_pred=y_pred)
        
        print("\n" + "="*40)
        print(f"SUCCESS! Model Accuracy: {accuracy*100:.2f}%")
        print("="*40)
        
    except ValueError as v:
        print(f"Data shape error: {v}. Try cleaning the Dataset folder.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
    
   # --- 5. PREDICTION TEST (FOR DEMO) ---
print("\n--- Testing a Single File ---")

# dynamically input path line
test_file = input("Enter the audio file path to test: ")

# ড্র্যাগ-অ্যান্ড-ড্রপ করলে উইন্ডোজে যে বাড়তি কোটেশন (" ") আসে, তা ক্লিন করার লজিক
test_file = test_file.strip().strip('"').strip("'")

if os.path.exists(test_file):
    test_feature = extract_feature(test_file, mfcc=True, chroma=True, mel=True)
    if test_feature is not None:
        prediction = model.predict([test_feature])
        print(f"\nFile: {test_file}")
        print(f"PREDICTED EMOTION IS: {prediction[0].upper()}")
    else:
        print("Feature extraction failed for the test file.")
else:
    print("Test file not found. Check the path!")