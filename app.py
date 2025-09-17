from flask import Flask, request, render_template, render_template_string, url_for, jsonify
import tensorflow as tf
import numpy as np
import os
import csv
from datetime import datetime
import google.generativeai as genai

app = Flask(__name__)

# ======== Oral Hygiene Sensor Data Setup ========
latest_data = {"temp": "--", "ph": "--"}

# ======== Model Setup ========
model_path = r'D:\Oral health hygiene monitoring system\model\oral_cancer_xception_model.h5'
model = tf.keras.models.load_model(model_path, compile=False)

labels = {0: 'cancer', 1: 'non-cancer', 2: 'pre-cancer'}
CONFIDENCE_THRESHOLD = 70

UPLOAD_FOLDER = os.path.join('static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ===== Gemini API Setup for Chatbot =====
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY')
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable not set.")

genai.configure(api_key=GEMINI_API_KEY)

gemini_model = genai.GenerativeModel(
    'gemini-1.5-flash',
    system_instruction="You are a helpful and friendly oral hygiene assistant. You provide simple, encouraging, and informative advice on oral health. Do not provide medical diagnoses or replace a professional opinion. When a user asks a question, provide a concise and helpful tip."
)

# ======== Image Preprocessing ========
def preprocess_image(image_path):
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(299, 299))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ======== Routes ========f

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/cancer-detection', methods=['GET', 'POST'])
def cancer_detection():
    if request.method == 'POST':
        if 'image' not in request.files or request.files['image'].filename == '':
            return render_template('cancer_detection.html', error="Please upload a valid image.")

        file = request.files['image']
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(file_path)

        img_array = preprocess_image(file_path)
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions)
        predicted_label = labels.get(predicted_index, "Unknown")
        confidence = 100 * np.max(predictions)

        if confidence < CONFIDENCE_THRESHOLD:
            predicted_label = "Unknown"

        return render_template(
            'result.html',
            label=predicted_label,
            confidence=round(confidence, 2),
            image_path=url_for('static', filename=f'uploads/{file.filename}')
        )

    return render_template('cancer_detection.html')

@app.route('/medical-assistant')
def medical_assistant():
    return render_template('medical_assistant.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    user_message = request.form.get('message', '')

    oral_health_keywords = ['oral', 'teeth', 'gums', 'mouth', 'breath', 'brush', 'floss', 'hygiene', 'dentist','Hii','hii','hello','Hello','Hi','hi']
    if not any(keyword in user_message.lower() for keyword in oral_health_keywords):
        return jsonify({
            'responses': ["I can only provide recommendations on oral health topics. Please ask a question related to your teeth, gums, or mouth."]
        })

    try:
        response = gemini_model.generate_content(user_message)
        recommendation_text = response.text
        return jsonify({'responses': [recommendation_text]})

    except Exception as e:
        print(f"Error calling Gemini API: {e}")
        return jsonify({
            'responses': ["I am currently unable to provide a recommendation. Please try again later."]
        })
    

@app.route('/sensor-dashboard')
def sensor_dashboard():
    try:
        temperature = float(latest_data["temp"])
    except (ValueError, TypeError):
        temperature = None  
    
    try:
        ph = float(latest_data["ph"])
    except (ValueError, TypeError):
        ph = None

    ph_tips = [
        "Normal oral pH ranges from 6.2 to 9.0.",
        "Low pH can lead to tooth erosion.",
        "Maintain oral pH by drinking water and avoiding sugary drinks."
    ]

    temp_tips = [
        "Normal oral temperature is about 28°C to 37°C.",
        "High temperature may indicate infection or inflammation.",
        "Consult a dentist if persistent high temperature is observed."
    ]

    return render_template(
        'sensor_dashboard.html',
        temperature=temperature,
        ph=ph,
        ph_tips=ph_tips,
        temp_tips=temp_tips
    )

@app.route('/oral-hygiene')
def oral_hygiene_dashboard():
    return render_template_string("""
    <!DOCTYPE html>
    <html>
    <head>
        <title>🦷 Oral Hygiene Monitoring</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
            body { font-family: Arial, sans-serif; background: #f0f8ff; text-align: center; padding: 20px; }
            h1 { color: #2e8b57; }
            .card { 
                background: white; border-radius: 10px; 
                box-shadow: 0 4px 8px rgba(0,0,0,0.1); 
                display: inline-block; padding: 20px; 
                margin: 10px; width: 200px;
            }
            .value { font-size: 2em; color: #2e8b57; font-weight: bold; }
        </style>
    </head>
    <body>
        <h1>🦷 Oral Hygiene Dashboard</h1>
        
        <div class="card">
            <div class="value" id="temp">{{ temp }}</div>
            <div>Temperature (°C)</div>
        </div>
        
        <div class="card">
            <div class="value" id="ph">{{ ph }}</div>
            <div>pH Level</div>
        </div>

        <p>Last update: <span id="datetime">--</span></p>

        <script>
            function fetchData() {
                fetch('/get_data')
                    .then(res => res.json())
                    .then(data => {
                        document.getElementById('temp').textContent = data.temp;
                        document.getElementById('ph').textContent = data.ph;
                        document.getElementById('datetime').textContent = data.datetime;
                    });
            }

            setInterval(fetchData, 2000);
            window.onload = fetchData;
        </script>
    </body>
    </html>
    """, temp=latest_data["temp"], ph=latest_data["ph"])

# ======== ✅ UPDATED DATA ROUTE ========
@app.route('/data', methods=['POST'])
def receive_data():
    global latest_data
    try:
        data = request.get_json(force=True)  # force parsing JSON
        print("📥 Received from ESP32:", data)

        temperature = data.get("temperature")
        ph = data.get("ph")

        latest_data["temp"] = f"{float(temperature):.2f}" if temperature is not None else "--"
        latest_data["ph"] = f"{float(ph):.2f}" if ph is not None else "--"

        return jsonify({
            "status": "OK",
            "received": {
                "temperature": latest_data["temp"],
                "ph": latest_data["ph"]
            }
        }), 200

    except Exception as e:
        print("❌ Error:", e)
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route('/get_data')
def get_data():
    return jsonify({
        "temp": latest_data["temp"],
        "ph": latest_data["ph"],
        "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
