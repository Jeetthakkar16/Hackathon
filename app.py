import cv2
from deepface import DeepFace
import numpy as np
from flask import Flask, render_template, redirect, Response, request, flash, url_for, jsonify
import requests
import json
import time
import os
import threading

app = Flask(__name__)
app.secret_key = "secret123"

# ================= CONFIG =================
ACCOUNT_ID = os.getenv("ACCOUNT_ID")
DB_ID = os.getenv("DB_ID")
API_TOKEN = os.getenv("API_TOKEN")

session = requests.Session()

# ================= GLOBAL =================
camera_active = False
cap = None

latest_frame = None
processed_frame = None

attendance_buffer = []
marked_today = set()

# ================= DB =================
def run_query(sql, params=None):
    url = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/d1/database/{DB_ID}/query"

    headers = {
        "Authorization": f"Bearer {API_TOKEN}",
        "Content-Type": "application/json"
    }

    payload = {"sql": sql}
    if params:
        payload["params"] = params

    try:
        res = session.post(url, headers=headers, json=payload, timeout=5)
        return res.json()
    except:
        return {"success": False}

def extract(res):
    try:
        return res["result"][0]["results"]
    except:
        return []

# ================= LOAD EMBEDDINGS =================
def load_embeddings():
    res = run_query("SELECT * FROM embeddings")
    rows = extract(res)

    db_emb, db_ids, db_names = [], [], []

    for r in rows:
        try:
            emb = np.array(json.loads(r["embedding"]))
            emb = emb / np.linalg.norm(emb)

            db_emb.append(emb)
            db_ids.append(r["student_id"])
            db_names.append(r["student_name"])
        except:
            continue

    return db_emb, db_ids, db_names

DB_EMB, DB_IDS, DB_NAMES = load_embeddings()

# ================= RECOGNITION =================
def recognize_face(face_img):
    try:
        emb = DeepFace.represent(
            img_path=face_img,
            model_name='Facenet',
            enforce_detection=False
        )

        if not emb:
            return "NoFace", None

        embedding = np.array(emb[0]['embedding'])
        embedding = embedding / np.linalg.norm(embedding)

        best_score = float('inf')
        best_id = None
        best_name = "Unknown"

        for i, db_emb in enumerate(DB_EMB):
            dist = np.linalg.norm(embedding - db_emb)

            if dist < best_score:
                best_score = dist
                best_id = DB_IDS[i]
                best_name = DB_NAMES[i]

        if best_score < 0.75:
            return best_name, best_id
        else:
            return "Unknown", None

    except:
        return "Error", None

# ================= CAMERA =================
@app.route('/start-camera')
def start_camera():
    global cap, camera_active

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        return jsonify({"error": "Camera failed"})

    camera_active = True
    return jsonify({"status": "started"})

# ================= CAPTURE =================
def capture_frames():
    global latest_frame

    while True:
        if not camera_active or cap is None:
            time.sleep(0.1)
            continue

        ret, frame = cap.read()
        if ret:
            latest_frame = frame

# ================= PROCESS =================
def process_faces():
    global processed_frame

    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    while True:
        if not camera_active or latest_frame is None:
            time.sleep(0.1)
            continue

        frame = latest_frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]

            if face is None or face.size == 0:
                continue

            face = cv2.resize(face, (160,160))

            name, sid = recognize_face(face)

            if sid and sid not in marked_today:
                marked_today.add(sid)
                attendance_buffer.append(sid)

            color = (0,255,0) if sid else (0,0,255)

            cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
            cv2.putText(frame, name, (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        processed_frame = frame

# ================= STREAM =================
def generate_frames():
    while True:
        if processed_frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
        else:
            frame = processed_frame

        ret, buffer = cv2.imencode('.jpg', frame)

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

        time.sleep(0.03)

# ================= ATTENDANCE =================
def flush_attendance():
    while True:
        if attendance_buffer:
            batch = attendance_buffer.copy()
            attendance_buffer.clear()

            for sid in batch:
                run_query(
                    "INSERT OR IGNORE INTO attendance (student_id, session_id, timestamp, status) VALUES (?, ?, datetime('now'), ?)",
                    [sid, "SESSION1", "Present"]
                )
        time.sleep(3)

# ================= THREADS =================
threading.Thread(target=capture_frames, daemon=True).start()
threading.Thread(target=process_faces, daemon=True).start()
threading.Thread(target=flush_attendance, daemon=True).start()

# ================= ROUTES =================

@app.route('/')
def home():
    return render_template("login.html")

@app.route('/login', methods=['POST'])
def login():
    email = request.form.get('email')
    password = request.form.get('password')

    res = run_query(
        "SELECT * FROM admins WHERE email=? AND password=?",
        [email, password]
    )

    if extract(res):
        return redirect(url_for('dashboard'))

    flash("Invalid login")
    return redirect('/')

@app.route('/dashboard')
def dashboard():
    students = extract(run_query("SELECT * FROM students"))
    attendance = extract(run_query("SELECT * FROM attendance"))

    total = len(students)
    present_ids = set([x["student_id"] for x in attendance])

    return render_template(
        "dashboard.html",
        total_students=total,
        present=len(present_ids),
        absent=total-len(present_ids),
        recent=attendance[-5:]
    )

@app.route('/add-student', methods=['GET','POST'])
def add_student():
    if request.method == 'POST':
        name = request.form.get('name')
        student_class = request.form.get('class')
        file = request.files.get('image')

        os.makedirs("static/uploads", exist_ok=True)

        filename = str(int(time.time())) + "_" + file.filename
        path = os.path.join("static/uploads", filename)
        file.save(path)

        image_path = f"/static/uploads/{filename}"

        emb = DeepFace.represent(path, model_name='Facenet', enforce_detection=False)
        vector = emb[0]['embedding']

        run_query(
            "INSERT INTO students (name,class,image) VALUES (?,?,?)",
            [name, student_class, image_path]
        )

        res = run_query("SELECT last_insert_rowid() as id")
        sid = extract(res)[0]["id"]

        run_query(
            "INSERT INTO embeddings (student_id,student_name,embedding) VALUES (?,?,?)",
            [sid, name, json.dumps(vector)]
        )

        global DB_EMB, DB_IDS, DB_NAMES
        DB_EMB, DB_IDS, DB_NAMES = load_embeddings()

        return redirect('/dashboard')

    return render_template("add_student.html")

@app.route('/students')
def students():
    data = extract(run_query("SELECT * FROM students"))
    return render_template("students.html", students=data)

@app.route('/attendance')
def attendance():
    data = extract(run_query("SELECT * FROM attendance"))
    return render_template("attendance.html", attendance=data)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/system-status')
def system_status():
    return jsonify({
        "camera": camera_active,
        "model": True,
        "detection": processed_frame is not None
    })

# ================= RUN =================
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=1232, debug=True)
