import os
import uuid
import cv2
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, redirect, url_for, flash, send_file, jsonify
from ultralytics import YOLO
from datetime import datetime
import pandas as pd
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import desc
from io import BytesIO
import base64

# Import OCR module
from ocr_utils import run_ocr_on_crop

# ---------- Flask setup ----------
app = Flask(__name__)
app.secret_key = "3UiDUzFW4fXZUqTmzIxAhaOdyA9rr6cF"

# ---------- Database ----------
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///id_detection.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

UPLOAD_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'static/results'
CROPPED_IDS_FOLDER = 'static/cropped_ids'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

for folder in [UPLOAD_FOLDER, OUTPUT_FOLDER, CROPPED_IDS_FOLDER]:
    os.makedirs(folder, exist_ok=True)

app.config.update(
    UPLOAD_FOLDER=UPLOAD_FOLDER,
    OUTPUT_FOLDER=OUTPUT_FOLDER,
    CROPPED_IDS_FOLDER=CROPPED_IDS_FOLDER
)

# ---------- Load YOLO ----------
MODEL_PATH = "model.pt"
model = YOLO(MODEL_PATH)

# ---------- DB Models ----------
class DetectionRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    image_path = db.Column(db.String(200))
    result_image_path = db.Column(db.String(200))
    cropped_id_path = db.Column(db.String(500))
    id_detected = db.Column(db.Boolean)
    detection_confidence = db.Column(db.Float)
    extracted_text = db.Column(db.Text)
    reason = db.Column(db.String(100))

class DetectionEvent(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    count = db.Column(db.Integer)

with app.app_context():
    db.create_all()

# ---------- Helpers ----------
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def dataurl_to_cv2_img(data_url):
    header, encoded = data_url.split(',', 1)
    img_bytes = base64.b64decode(encoded)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

# ---------- Routes ----------
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file selected', 'error')
            return redirect(request.url)
        files = request.files.getlist('file')
        if not files or all(file.filename == '' for file in files):
            flash('No files selected', 'error')
            return redirect(request.url)

        results = []
        for file in files:
            if not allowed_file(file.filename):
                flash(f'Invalid file type: {file.filename}', 'error')
                continue
            try:
                np_img = np.frombuffer(file.read(), np.uint8)
                img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
                unique_id = str(uuid.uuid4())[:8]
                upload_path = os.path.join(UPLOAD_FOLDER, f"upload_{unique_id}.jpg")
                cv2.imwrite(upload_path, img)

                result_path = os.path.join(OUTPUT_FOLDER, f"result_{unique_id}.jpg")
                detection_results = model.predict(img, conf=0.5, verbose=False)

                cropped_id_paths, id_detected, detection_confidence, extracted_text = [], False, 0.0, ""
                class_names = model.names

                for result in detection_results:
                    im_array = result.plot()
                    Image.fromarray(im_array[..., ::-1]).save(result_path)
                    for box in result.boxes:
                        cls_id = int(box.cls)
                        class_name = class_names.get(cls_id, str(cls_id)) if isinstance(class_names, dict) else class_names[cls_id]
                        conf = float(box.conf)
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int).tolist()
                        if class_name.lower() in ["id_card", "card", "person_with_id", "withid"]:
                            id_detected = True
                            detection_confidence = max(detection_confidence, conf)
                            crop = img[y1:y2, x1:x2]
                            if crop.size > 0:
                                cropped_id_path = os.path.join(CROPPED_IDS_FOLDER, f"cropped_id_{unique_id}_{len(cropped_id_paths)}.jpg")
                                cv2.imwrite(cropped_id_path, crop)
                                cropped_id_paths.append(cropped_id_path)
                                txt = run_ocr_on_crop(crop)
                                if txt:
                                    extracted_text += txt + " "

                record = DetectionRecord(
                    image_path=upload_path,
                    result_image_path=result_path,
                    cropped_id_path=",".join(cropped_id_paths) if cropped_id_paths else None,
                    id_detected=id_detected,
                    detection_confidence=detection_confidence,
                    extracted_text=extracted_text.strip()
                )
                db.session.add(record)
                db.session.commit()

                results.append({
                    'id_detected': id_detected,
                    'detection_confidence': detection_confidence,
                    'original_image': upload_path.replace('\\', '/'),
                    'result_image': result_path.replace('\\', '/'),
                    'cropped_images': [p.replace('\\', '/') for p in cropped_id_paths],
                    'extracted_text': extracted_text.strip(),
                    'record_id': record.id
                })
            except Exception as e:
                flash(f'Error processing image {file.filename}: {str(e)}', 'error')
                continue
        return render_template('index.html', **results[0]) if len(results) == 1 else render_template('index.html', multiple_results=results)

    total_detections = DetectionRecord.query.count()
    today_detections = DetectionRecord.query.filter(db.func.date(DetectionRecord.timestamp) == datetime.utcnow().date()).count()
    recent_detections = DetectionRecord.query.order_by(desc(DetectionRecord.timestamp)).limit(5).all()
    return render_template('index.html', total_detections=total_detections, today_detections=today_detections, recent_detections=recent_detections)

@app.route('/webcam')
def webcam_page():
    return render_template('webcam.html')

@app.route('/webcam_process', methods=['POST'])
def webcam_process():
    try:
        payload = request.get_json(force=True)
        img_data = payload.get('image')
        if not img_data:
            return jsonify({'success': False, 'error': 'No image received'}), 400
        img = dataurl_to_cv2_img(img_data)
        if img is None:
            return jsonify({'success': False, 'error': 'Invalid image data'}), 400
        unique_id = str(uuid.uuid4())[:8]
        capture_path = os.path.join(UPLOAD_FOLDER, f"webcam_{unique_id}.jpg")
        cv2.imwrite(capture_path, img)

        detection_results = model.predict(img, conf=0.4, verbose=False)
        id_detected, detection_confidence, extracted_text, cropped_dataurl = False, 0.0, "", None
        class_names = model.names
        for result in detection_results:
            for box in result.boxes:
                cls_id = int(box.cls)
                class_name = class_names.get(cls_id, str(cls_id)) if isinstance(class_names, dict) else class_names[cls_id]
                conf = float(box.conf)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int).tolist()
                if class_name.lower() in ["id_card", "card", "withid"]:
                    id_detected, detection_confidence = True, max(detection_confidence, conf)
                    crop = img[y1:y2, x1:x2]
                    if crop.size > 0:
                        txt = run_ocr_on_crop(crop)
                        if txt:
                            extracted_text += txt + " "
                            _, buffer = cv2.imencode('.jpg', crop)
                            cropped_dataurl = 'data:image/jpeg;base64,' + base64.b64encode(buffer).decode('utf-8')
        record = DetectionRecord(image_path=capture_path, result_image_path=None, cropped_id_path=None, id_detected=id_detected, detection_confidence=detection_confidence, extracted_text=extracted_text.strip())
        db.session.add(record)
        db.session.commit()
        return jsonify({'success': True, 'id_detected': id_detected, 'detection_confidence': detection_confidence, 'extracted_text': extracted_text.strip(), 'cropped_image': cropped_dataurl})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/dashboard')
def dashboard():
    total_detections = DetectionRecord.query.count()
    today_detections = DetectionRecord.query.filter(db.func.date(DetectionRecord.timestamp) == datetime.utcnow().date()).count()
    id_detections = DetectionRecord.query.filter_by(id_detected=True).count()
    daily_counts = db.session.query(db.func.date(DetectionRecord.timestamp).label('date'), db.func.count(DetectionRecord.id).label('count')).group_by(db.func.date(DetectionRecord.timestamp)).order_by(db.func.date(DetectionRecord.timestamp)).all()
    recent_detections = DetectionRecord.query.order_by(desc(DetectionRecord.timestamp)).limit(10).all()
    return render_template('dashboard.html', total_detections=total_detections, today_detections=today_detections, id_detections=id_detections, daily_counts=daily_counts, recent_detections=recent_detections)

@app.route('/search')
def search():
    query = request.args.get('q', '')
    date_filter = request.args.get('date', '')
    search_query = DetectionRecord.query
    if query:
        search_query = search_query.filter(DetectionRecord.extracted_text.ilike(f'%{query}%'))
    if date_filter:
        search_query = search_query.filter(db.func.date(DetectionRecord.timestamp) == date_filter)
    results = search_query.order_by(desc(DetectionRecord.timestamp)).all()
    return render_template('search.html', results=results, query=query, date_filter=date_filter)

@app.route('/export')
def export_data():
    start_date, end_date = request.args.get('start_date', ''), request.args.get('end_date', '')
    query = DetectionRecord.query
    if start_date: query = query.filter(DetectionRecord.timestamp >= start_date)
    if end_date: query = query.filter(DetectionRecord.timestamp <= end_date)
    records = query.all()
    data = [{
        'ID': r.id,
        'Timestamp': r.timestamp,
        'ID Detected': 'Yes' if r.id_detected else 'No',
        'Confidence': f"{r.detection_confidence*100:.1f}%" if r.detection_confidence else 'N/A',
        'Extracted Text': r.extracted_text,
        'Reason': r.reason or 'N/A'
    } for r in records]
    df = pd.DataFrame(data)
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='ID Detections', index=False)
    output.seek(0)
    return send_file(output, mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', as_attachment=True, download_name=f'id_detections_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx')

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)
