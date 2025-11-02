from flask import Flask, request, jsonify, render_template
import base64, io, os, sqlite3
from datetime import datetime
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN
from emotiefflib.facial_analysis import EmotiEffLibRecognizer, get_model_list

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# -------------------- DATABASE --------------------
def init_db():
    conn = sqlite3.connect("emotion_app.db", check_same_thread=False)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            image_path TEXT NOT NULL,
            emotion TEXT NOT NULL,
            confidence REAL NOT NULL
        )
    """)
    conn.commit()
    return conn

conn = init_db()

def save_result(name, image_path, emotion, confidence):
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO usage (name, timestamp, image_path, emotion, confidence) VALUES (?, ?, ?, ?, ?)",
        (name, datetime.utcnow().isoformat(), image_path, emotion, confidence)
    )
    conn.commit()

# -------------------- MODEL --------------------
device = "cpu"
mtcnn = MTCNN(keep_all=False, post_process=False, min_face_size=40, device=device)
model_name = get_model_list()[0]
recognizer = EmotiEffLibRecognizer(engine="torch", model_name=model_name, device=device)

def detect_first_face(frame: np.ndarray):
    boxes, probs = mtcnn.detect(frame)
    if boxes is None or probs is None:
        return None
    idx = np.argmax(probs)
    x1, y1, x2, y2 = boxes[idx].astype(int)
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    return frame[y1:y2, x1:x2, :]

def classify_emotion(face_img: np.ndarray):
    features = recognizer.extract_features(face_img)
    labels, scores = recognizer.classify_emotions(features, logits=False)
    label = labels[0]
    class_map = recognizer.idx_to_emotion_class
    inv_map = {v: k for k, v in class_map.items()}
    idx = inv_map[label]
    confidence = float(scores[0][idx])
    return label, confidence

# -------------------- ROUTES --------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        name = request.form.get('name', 'Anonymous')
        image_base64 = request.form.get('image_base64')
        if not image_base64:
            return jsonify({"error": "No image provided"}), 400

        header, encoded = image_base64.split(',', 1)
        img_bytes = base64.b64decode(encoded)
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        frame = np.array(img)

        face = detect_first_face(frame)
        if face is None:
            return jsonify({"error": "No face detected"}), 400

        emotion, confidence = classify_emotion(face)

        filename = f"{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{name}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        img.save(filepath)

        save_result(name, filepath, emotion, confidence)

        return jsonify({
            "emotion": emotion,
            "confidence": confidence,
            "image_path": "/" + filepath
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/history')
def history():
    cursor = conn.cursor()
    rows = cursor.execute("SELECT name, timestamp, emotion, confidence FROM usage ORDER BY id DESC LIMIT 50").fetchall()
    return jsonify([{
        "name": r[0],
        "timestamp": r[1],
        "emotion": r[2],
        "confidence": r[3]
    } for r in rows])

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=8080)

