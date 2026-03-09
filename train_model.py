"""
╔══════════════════════════════════════════════════════════════╗
║   SIGN LANGUAGE MODEL TRAINER                               ║
║   Collect your own data → Train a real ML model             ║
╚══════════════════════════════════════════════════════════════╝

USAGE:
  python src/train_model.py

This script:
1. Opens your webcam
2. You show each letter for 3 seconds
3. Saves 100 samples per letter
4. Trains RandomForestClassifier
5. Saves model to models/sign_model.pkl

Then app.py will use YOUR trained model!
"""

import cv2
import numpy as np
import mediapipe as mp
import pickle, os, time, json
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ── Config ────────────────────────────────────────────────────
LETTERS        = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
SAMPLES_PER    = 100        # samples to collect per letter
COUNTDOWN      = 3          # seconds to prepare per letter
COLLECT_SEC    = 4          # seconds to collect per letter
DATA_PATH      = 'data/landmark_data.pkl'
MODEL_PATH     = 'models/sign_model.pkl'
os.makedirs('data',   exist_ok=True)
os.makedirs('models', exist_ok=True)

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def extract_landmarks(hand_lms):
    pts = np.array([[lm.x, lm.y] for lm in hand_lms.landmark])
    pts -= pts[0]
    scale = np.max(np.abs(pts)) + 1e-6
    pts /= scale
    return pts.flatten()

# ─────────────────────────────────────────
# MODE 1: COLLECT DATA (with webcam)
# ─────────────────────────────────────────
def collect_data(letters_to_collect=None):
    if letters_to_collect is None:
        letters_to_collect = LETTERS

    print("\n🎥 Starting data collection...")
    print("Show each ASL letter when prompted.")
    print("Press Q to quit early.\n")

    data   = {}
    labels = []

    # Load existing data if any
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH, 'rb') as f:
            saved = pickle.load(f)
            data   = saved.get('data', {})
            print(f"✅ Loaded existing data: {sum(len(v) for v in data.values())} samples")

    cap = cv2.VideoCapture(0)
    with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
        for letter in letters_to_collect:
            print(f"\n📍 Get ready for letter: {letter}")
            samples = data.get(letter, [])

            # Countdown
            start = time.time()
            while time.time() - start < COUNTDOWN:
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1)
                remaining = COUNTDOWN - int(time.time() - start)
                cv2.putText(frame, f"PREPARE: {letter}", (50,80),
                            cv2.FONT_HERSHEY_DUPLEX, 2, (0,255,200), 3)
                cv2.putText(frame, f"Starting in {remaining}...", (50,150),
                            cv2.FONT_HERSHEY_PLAIN, 2, (200,200,200), 2)
                cv2.imshow('Data Collector — Sign Language', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'): break

            # Collect
            collect_start = time.time()
            while time.time() - collect_start < COLLECT_SEC and len(samples) < SAMPLES_PER:
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1)
                rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res   = hands.process(rgb)

                if res.multi_hand_landmarks:
                    lm_data = extract_landmarks(res.multi_hand_landmarks[0])
                    samples.append(lm_data)
                    mp_drawing.draw_landmarks(frame, res.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)

                progress = len(samples) / SAMPLES_PER
                bar_w    = int(400 * progress)
                cv2.rectangle(frame, (50,400), (450,420), (30,30,30), -1)
                cv2.rectangle(frame, (50,400), (50+bar_w,420), (0,255,200), -1)
                cv2.putText(frame, f"COLLECTING: {letter}  [{len(samples)}/{SAMPLES_PER}]",
                            (50,80), cv2.FONT_HERSHEY_DUPLEX, 1.5, (0,255,200), 2)

                cv2.imshow('Data Collector — Sign Language', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'): break

            data[letter] = samples
            print(f"   ✅ {letter}: {len(samples)} samples collected")

    cap.release()
    cv2.destroyAllWindows()

    with open(DATA_PATH, 'wb') as f:
        pickle.dump({'data': data}, f)
    print(f"\n💾 Data saved: {DATA_PATH}")
    print(f"   Total samples: {sum(len(v) for v in data.values())}")
    return data

# ─────────────────────────────────────────
# MODE 2: GENERATE SYNTHETIC DATA (no webcam)
# ─────────────────────────────────────────
def generate_synthetic_data(samples_per=200):
    """Generate realistic synthetic landmark data for each letter"""
    print("\n🔮 Generating synthetic training data...")
    np.random.seed(42)

    # ASL landmark templates (simplified geometry per letter)
    templates = {
        'A': {'fingers_up': [0,0,0,0], 'thumb_out': 0.1},
        'B': {'fingers_up': [1,1,1,1], 'thumb_out': 0.0},
        'C': {'fingers_up': [0.5,0.5,0.5,0.5], 'thumb_out': 0.5},
        'D': {'fingers_up': [1,0,0,0], 'thumb_out': 0.2},
        'E': {'fingers_up': [0.2,0.2,0.2,0.2], 'thumb_out': 0.0},
        'F': {'fingers_up': [0,1,1,1], 'thumb_out': 0.3},
        'I': {'fingers_up': [0,0,0,1], 'thumb_out': 0.1},
        'L': {'fingers_up': [1,0,0,0], 'thumb_out': 0.9},
        'V': {'fingers_up': [1,1,0,0], 'thumb_out': 0.1},
        'W': {'fingers_up': [1,1,1,0], 'thumb_out': 0.1},
        'Y': {'fingers_up': [0,0,0,1], 'thumb_out': 0.9},
    }
    # Fill remaining letters
    for l in 'GHJKMNOPQRSTUXZ':
        templates[l] = {
            'fingers_up': [random.uniform(0,1) for _ in range(4)],
            'thumb_out':  random.uniform(0,0.8)
        }

    import random
    X, y = [], []
    for letter, tmpl in templates.items():
        for _ in range(samples_per):
            # Create base 42-feature vector (21 landmarks × 2)
            pts = np.zeros((21, 2))
            noise = 0.05

            # Simulate finger positions
            fu = tmpl['fingers_up']
            to = tmpl['thumb_out']

            # Index finger (landmarks 5-8)
            ext = fu[0] + random.uniform(-noise, noise)
            pts[8] = [0.0 + random.gauss(0, 0.02), -0.5 * ext + random.gauss(0,0.02)]
            pts[7] = [0.0 + random.gauss(0, 0.02), -0.35 * ext + random.gauss(0,0.02)]
            pts[6] = [0.0 + random.gauss(0, 0.02), -0.2 * ext + random.gauss(0,0.02)]
            pts[5] = [0.05, -0.1 + random.gauss(0, 0.02)]

            # Middle (9-12)
            ext = fu[1] + random.uniform(-noise, noise)
            pts[12] = [0.1 + random.gauss(0,0.02), -0.5*ext + random.gauss(0,0.02)]
            pts[11] = [0.1 + random.gauss(0,0.02), -0.35*ext + random.gauss(0,0.02)]

            # Ring (13-16)
            ext = fu[2] + random.uniform(-noise, noise)
            pts[16] = [0.2 + random.gauss(0,0.02), -0.45*ext + random.gauss(0,0.02)]

            # Pinky (17-20)
            ext = fu[3] + random.uniform(-noise, noise)
            pts[20] = [0.3 + random.gauss(0,0.02), -0.4*ext + random.gauss(0,0.02)]

            # Thumb
            pts[4] = [to * 0.4 + random.gauss(0,0.03), -0.1 + random.gauss(0,0.02)]

            # Normalize
            pts -= pts[0]
            scale = max(np.max(np.abs(pts)), 1e-6)
            pts /= scale

            X.append(pts.flatten())
            y.append(letter)

    X = np.array(X)
    y = np.array(y)
    print(f"✅ Generated {len(X)} samples for {len(set(y))} classes")
    return X, y

# ─────────────────────────────────────────
# TRAIN MODEL
# ─────────────────────────────────────────
def train_model(X, y):
    print("\n🏋️  Training Sign Language Classifier...")

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, stratify=y_enc, random_state=42
    )

    # Pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('clf',    RandomForestClassifier(
            n_estimators=200, max_depth=20,
            min_samples_split=4, random_state=42, n_jobs=-1
        ))
    ])

    # Cross validation
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='accuracy')
    print(f"   CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Train final model
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"   Test Accuracy: {acc:.4f}")

    # Per-class report
    labels = le.inverse_transform(sorted(set(y_enc)))
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Feature importance plot
    feat_imp = pipeline.named_steps['clf'].feature_importances_
    top_idx  = np.argsort(feat_imp)[-10:]
    plt.figure(figsize=(10,5))
    plt.barh(range(10), feat_imp[top_idx], color='#00ffe7', alpha=0.8)
    plt.yticks(range(10), [f"LM_{i//2}_{'x' if i%2==0 else 'y'}" for i in top_idx])
    plt.xlabel('Feature Importance')
    plt.title('Top 10 Most Important Hand Landmarks')
    plt.tight_layout()
    plt.savefig('models/feature_importance.png', dpi=150, bbox_inches='tight')
    print("\n✅ Feature importance plot saved")

    # Save
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump({'model': pipeline, 'encoder': le, 'accuracy': acc}, f)
    print(f"\n💾 Model saved: {MODEL_PATH}")
    print(f"   Accuracy: {acc:.4f}")
    return pipeline, le

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == '__main__':
    import random
    print("="*60)
    print("  SIGN LANGUAGE MODEL TRAINER")
    print("="*60)
    print("\nOptions:")
    print("  1 → Collect real data with webcam (best accuracy)")
    print("  2 → Generate synthetic data (no webcam needed)")
    choice = input("\nChoose [1/2]: ").strip()

    if choice == '1':
        letters = input("Which letters? (Enter for all, or e.g. ABCDE): ").strip().upper()
        letters = list(letters) if letters else None
        data    = collect_data(letters)
        all_X, all_y = [], []
        for letter, samples in data.items():
            for s in samples:
                all_X.append(s)
                all_y.append(letter)
        X = np.array(all_X)
        y = np.array(all_y)
    else:
        X, y = generate_synthetic_data(samples_per=300)

    train_model(X, y)
    print("\n✅ Done! Now run: streamlit run src/app.py")
