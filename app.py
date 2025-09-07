from flask import Flask, render_template, request, url_for
from ultralytics import YOLO
import os, uuid
from werkzeug.utils import secure_filename
from datetime import datetime

# ===== CONFIG =====
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MODEL_PATH = "model/best (1).pt"

# สำหรับ Classification
PROB_THRESHOLD = 0.50   # แสดงคลาสที่ prob >= 50%
TOPK = 5                # จำกัดสูงสุด 5 คลาสต่อรูป

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# โหลดโมเดล
model = YOLO(MODEL_PATH)

# Mapping: label -> ข้อมูลโภชนาการ
LABEL_INFO = {
    "Nitrogen": {
        "thai": "ขาดไนโตรเจน (N)",
        "symptoms": "ใบเหลืองซีด โดยเฉพาะใบแก่ ใบเล็ก ต้นแคระแกร็น",
        "advice": "เสริมปุ๋ยไนโตรเจนและดูแลการให้น้ำสม่ำเสมอ",
        "fertilizer": "46-0-0 หรือ 21-0-0"
    },
    "Phosphorus": {
        "thai": "ขาดฟอสฟอรัส (P)",
        "symptoms": "ใบเขียวเข้มอมม่วง ระบบรากไม่แข็งแรง การเจริญเติบโตชะงัก",
        "advice": "ใส่ปุ๋ยฟอสฟอรัสและพรวนดินเพื่อช่วยการดูดซึม",
        "fertilizer": "18-46-0 หรือ 0-46-0 (TSP)"
    },
    "Potassium": {
        "thai": "ขาดโพแทสเซียม (K)",
        "symptoms": "ขอบใบไหม้/แห้ง ใบแก่เป็นก่อน ลำต้นอ่อนแอ",
        "advice": "เสริมโพแทสเซียมและควบคุมความชื้น/ความเค็มของดิน",
        "fertilizer": "0-0-60 (MOP)"
    },
    "Magnesium": {
        "thai": "ขาดแมกนีเซียม (Mg)",
        "symptoms": "ระหว่างเส้นใบซีด เหลืองเป็นร่างแห ใบแก่เป็นก่อน",
        "advice": "ให้แมกนีเซียมพ่นทางใบหรือใส่ทางดิน",
        "fertilizer": "คีเซอร์ไรท์ หรือ โดโลไมท์"
    }
}

def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def unique_filename(name: str) -> str:
    """ป้องกันชื่อไฟล์ซ้ำ"""
    base = secure_filename(os.path.splitext(name)[0])
    ext = os.path.splitext(name)[1].lower()
    return f"{base}-{uuid.uuid4().hex[:8]}{ext}"

def extract_multi_findings(result):
    findings = []

    # ===== Classification =====
    if getattr(result, "probs", None) is not None:
        probs = getattr(result.probs, "data", None)
        pairs = []
        if probs is not None:
            float_probs = probs.squeeze().tolist()
            if not isinstance(float_probs, list):
                float_probs = [float(float_probs)]
            pairs = [(i, float(p)) for i, p in enumerate(float_probs)]
            pairs = [(i, p) for i, p in pairs if p >= PROB_THRESHOLD]
            pairs.sort(key=lambda x: x[1], reverse=True)
            pairs = pairs[:TOPK]
        else:
            # fallback top5
            top5_idx = getattr(result.probs, "top5", [])
            top5_conf = getattr(result.probs, "top5conf", [])
            if top5_idx is not None and top5_conf is not None:
                idx_list = top5_idx.tolist() if hasattr(top5_idx, "tolist") else list(top5_idx)
                conf_list = top5_conf.tolist() if hasattr(top5_conf, "tolist") else list(top5_conf)
                pairs = [(int(i), float(c)) for i, c in zip(idx_list, conf_list)]

        for cid, p in pairs:
            label_en = result.names[int(cid)]
            info = LABEL_INFO.get(label_en, {})
            findings.append({
                "label_en": label_en,
                "label_th": info.get("thai", label_en),
                "conf": round(p * 100.0, 2),
                "symptoms": info.get("symptoms", "—"),
                "advice": info.get("advice", "—"),
                "fertilizer": info.get("fertilizer", "—"),
                "count": None
            })
        return findings

    # ===== Detection/Segmentation =====
    boxes = getattr(result, "boxes", None)
    if boxes is not None and getattr(boxes, "cls", None) is not None and len(boxes) > 0:
        per_class = {}
        for i in range(len(boxes)):
            cid = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item()) if getattr(boxes, "conf", None) is not None else 0.0
            name = result.names[cid]
            if name not in per_class:
                per_class[name] = {"max_conf": conf, "count": 1}
            else:
                per_class[name]["count"] += 1
                if conf > per_class[name]["max_conf"]:
                    per_class[name]["max_conf"] = conf
        for label_en, meta in sorted(per_class.items(), key=lambda kv: kv[1]["max_conf"], reverse=True):
            info = LABEL_INFO.get(label_en, {})
            findings.append({
                "label_en": label_en,
                "label_th": info.get("thai", label_en),
                "conf": round(meta["max_conf"] * 100.0, 2),
                "symptoms": info.get("symptoms", "—"),
                "advice": info.get("advice", "—"),
                "fertilizer": info.get("fertilizer", "—"),
                "count": meta["count"]
            })
        return findings

    return findings

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        files = request.files.getlist("files")  # ต้องตรงกับ name="files"
        if not files:
            return render_template("index.html", error="กรุณาเลือกไฟล์")
        if len(files) > 5:
            return render_template("index.html", error="อัปโหลดได้สูงสุด 5 รูป")

        results_all = []
        for f in files:
            if not f or f.filename == "" or not allowed_file(f.filename):
                continue

            filename = unique_filename(f.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            f.save(filepath)

            try:
                result = model(filepath)[0]
                findings = extract_multi_findings(result)
            except Exception as e:
                findings = []
                error_msg = str(e)
            else:
                error_msg = None

            results_all.append({
                "image_url": url_for("static", filename=f"uploads/{filename}"),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "findings": findings,
                "error": error_msg
            })

        return render_template("result.html",
                               results=results_all,
                               prob_threshold=int(PROB_THRESHOLD*100),
                               topk=TOPK)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
