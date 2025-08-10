from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import os
import pandas as pd
import numpy as np
import pytesseract
from PIL import Image
import fitz  # PyMuPDF
import re
import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Configure Tesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Flask setup
app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'pdf'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load ML model
with open('disease_model.pkl', 'rb') as f:
    ml_model = pickle.load(f)

# Load CNN model
cnn_model = load_model('report_cnn_model.h5')

# Load datasets
symptom_df = pd.read_csv('batch-1.csv')
symptom_columns = [col for col in symptom_df.columns if col not in ['disease', 'tests']]
disease_tests = symptom_df.drop_duplicates('disease').set_index('disease')['tests'].to_dict()

# Load test ranges from Excel
def load_test_ranges():
    df = pd.read_excel('values.xlsx', engine='openpyxl')
    ranges = {}
    for _, row in df.iterrows():
        test_name = row['test'].strip().lower()
        if row['type'] == 'numeric':
            ranges[test_name] = {
                'min': float(row['min']),
                'max': float(row['max']),
                'unit': row['unit'],
                'type': 'numeric'
            }
        else:
            ranges[test_name] = {
                'expected': (str(row['min']).strip().lower(), str(row['max']).strip().lower()),
                'type': 'categorical'
            }
    return ranges

test_ranges = load_test_ranges()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html', symptoms=sorted(symptom_columns))

@app.route('/process_symptoms', methods=['POST'])
def process_symptoms():
    data = request.get_json()
    selected_symptoms = set(sym.lower().replace(" ", "_").strip() for sym in data.get('symptoms', []))

    if len(selected_symptoms) < 3:
        return jsonify({
            'status': 'need_more',
            'message': 'Please enter at least 3 symptoms to proceed with diagnosis.'
        })

    df = pd.read_csv("batch-1.csv")
    symptom_columns = [col for col in df.columns if col not in ['disease', 'tests']]

    max_match = 0
    predicted_disease = None

    for _, row in df.iterrows():
        disease_symptoms = set([col for col in symptom_columns if row[col] == 1])
        match_count = len(disease_symptoms & selected_symptoms)
        if match_count > max_match:
            max_match = match_count
            predicted_disease = row['disease']

    if not predicted_disease:
        return jsonify({
            'status': 'fail',
            'message': 'Could not identify a disease from the given symptoms.'
        })

    recommended_tests = disease_tests.get(predicted_disease, "Tests not available")

    return jsonify({
        'status': 'ok',
        'prediction': predicted_disease,
        'match_count': max_match,
        'match_percent': f"{(max_match / len(symptom_columns)) * 100:.2f}%",
        'tests': recommended_tests
    })

@app.route('/upload_report', methods=['POST'])
def upload_report():
    if 'report' not in request.files:
        return jsonify({'status': 'invalid', 'message': 'No file uploaded'}), 400

    file = request.files['report']
    disease = request.form.get('disease', 'Unknown')

    if file.filename == '':
        return jsonify({'status': 'invalid', 'message': 'No selected file'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        extracted_text = extract_text(filepath)
        confirmed = classify_report(filepath)
        disease_tests_list = [t.strip().lower() for t in disease_tests.get(disease, "").split(',')]

        matched_tests = []
        response_summary = []

        for test in disease_tests_list:
            for key in test_ranges.keys():
                if test in key or key in test:
                    match = extract_test_value(key, extracted_text)
                    if match:
                        test_info = test_ranges[key]
                        if test_info['type'] == 'numeric':
                            value, unit = match
                            interpretation = f"{key.title()} = {value} {unit} (Expected: {test_info['min']}-{test_info['max']} {unit})"
                            if value < test_info['min'] or value > test_info['max']:
                                response_summary.append(f"\u274c {interpretation} → Abnormal")
                            else:
                                response_summary.append(f"✅ {interpretation} → Normal")
                        else:
                            value = match[0].lower()
                            expected_yes, expected_no = test_info['expected']
                            if value == expected_yes:
                                response_summary.append(f"✅ {key.title()} = {value} → Normal")
                            else:
                                response_summary.append(f"❌ {key.title()} = {value} → Abnormal")
                        matched_tests.append(key)

        if not matched_tests:
            return jsonify({
                'status': 'wrong_report',
                'message': '❌ Uploaded report does not contain the required test(s) for this disease.'
            })

        is_abnormal = any("❌" in s for s in response_summary)
        final_confirmation = bool(confirmed and is_abnormal)

        return jsonify({
            'confirmed': final_confirmation,
            'summary': response_summary,
            'cnn_classification': 'abnormal' if confirmed else 'normal',
            'message': (
                f"{'\u2705' if final_confirmation else '⚠\ufe0f'} Report analysis "
                f"{'confirms' if final_confirmation else 'does not confirm'} the presence of {disease}."
            ),
            'status': 'ok'
        })

    except Exception as e:
        print("Error during report processing:", e)
        return jsonify({'status': 'error', 'message': 'Failed to process the report'}), 500

def extract_text(filepath):
    if filepath.lower().endswith('.pdf'):
        text = ""
        with fitz.open(filepath) as doc:
            for page in doc:
                text += page.get_text()
        return text
    else:
        img = Image.open(filepath)
        return pytesseract.image_to_string(img)

def classify_report(image_path):
    try:
        if not image_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            print("CNN skipped: not an image file.")
            return False
        img = load_img(image_path, target_size=(224, 224))
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        prediction = cnn_model.predict(img_array)[0]
        return prediction[0] > 0.5
    except Exception as e:
        print("CNN prediction failed:", e)
        return False

def extract_test_value(test_name, text):
    pattern = re.compile(rf"{test_name}.*?(\d+\.?\d*)\s*([a-zA-Z/%]+)?", re.IGNORECASE)
    match = pattern.search(text)
    if match:
        value = float(match.group(1))
        unit = match.group(2) or ''
        return value, unit.strip()
    return None

if __name__ == '__main__':
    app.run(debug=True)
