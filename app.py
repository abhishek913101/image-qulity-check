from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import os

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------- IMAGE QUALITY FUNCTIONS ---------------- #

def blur_score(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def lighting_score(gray):
    return gray.mean()

def skew_angle(gray):
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)

    if lines is None:
        return 0

    angles = []
    for rho, theta in lines[:, 0]:
        angle = (theta - np.pi / 2) * (180 / np.pi)
        angles.append(angle)

    return np.median(angles)

def analyze_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    issues = []

    # Blur check
    if blur_score(gray) < 100:
        issues.append("Image is blurry")

    # Lighting check
    light = lighting_score(gray)
    if light < 60:
        issues.append("Image is too dark")
    elif light > 200:
        issues.append("Image is overexposed")

    # Angle check
    angle = skew_angle(gray)
    if abs(angle) > 5:
        issues.append(f"Image tilted by {round(angle, 2)}°")

    if issues:
        return False, issues
    return True, ["Image quality is good"]

# ---------------- ROUTES ---------------- #

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    file = request.files.get("image")
    if not file:
        return jsonify({"success": False, "feedback": ["No image uploaded"]})

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    img = cv2.imread(path)
    ok, feedback = analyze_image(img)

    return jsonify({
        "success": ok,
        "feedback": feedback
    })

if __name__ == "__main__":
    app.run(debug=True)
