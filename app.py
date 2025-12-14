from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import requests
import json
from gesture_classifier import classifier # Import our ML Model

app = Flask(__name__)
CORS(app)


API_KEY = "Enter your API key here" 

TTS_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-tts:generateContent?key={API_KEY}"
TRANSLATE_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-09-2025:generateContent?key={API_KEY}"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict_gesture', methods=['POST'])
def predict_gesture():
    """
    Receives hand landmarks from frontend, uses Python ML model to predict gesture.
    """
    try:
        data = request.json
        landmarks = data.get('landmarks')
        
        if not landmarks:
            return jsonify({"gesture": "Waiting..."})

        # Use our Python ML Class to predict
        gesture_name = classifier.predict(landmarks)
        
        return jsonify({"gesture": gesture_name})
    except Exception as e:
        print("Error in prediction:", e)
        return jsonify({"gesture": "Error"})

@app.route('/process_speech', methods=['POST'])
def process_speech():
    try:
        data = request.json
        text = data.get('text')
        target_lang = data.get('lang')
        voice_name = data.get('voice')
        
        if not text:
            return jsonify({"error": "No text provided"}), 400

        # 1. TRANSLATION (Gemini API)
        final_text = text
        if target_lang != "English" and text != "Okay":
            prompt = f"Correct this english sentence: '{text}', then translate it to {target_lang}. Return ONLY the translated text."
            
            trans_payload = { "contents": [{ "parts": [{ "text": prompt }] }] }
            trans_response = requests.post(TRANSLATE_URL, json=trans_payload)
            trans_data = trans_response.json()
            
            if 'candidates' in trans_data:
                final_text = trans_data['candidates'][0]['content']['parts'][0]['text'].strip()
            else:
                return jsonify({"error": "Translation failed", "details": trans_data}), 500

        # 2. TEXT-TO-SPEECH (Gemini API)
        tts_payload = {
            "contents": [{ "parts": [{ "text": final_text }] }],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": { "voiceConfig": { "prebuiltVoiceConfig": { "voiceName": voice_name } } }
            }
        }

        tts_response = requests.post(TTS_URL, json=tts_payload)
        tts_data = tts_response.json()

        if 'candidates' in tts_data:
            audio_base64 = tts_data['candidates'][0]['content']['parts'][0]['inlineData']['data']
            return jsonify({
                "original_text": text,
                "translated_text": final_text,
                "audio_base64": audio_base64
            })
        else:
            return jsonify({"error": "TTS failed", "details": tts_data}), 500

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)