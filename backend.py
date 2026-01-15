from google.colab import drive
drive.mount('/content/drive')
from flask import Flask, request, jsonify
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import pickle
import base64
from io import BytesIO
from PIL import Image

app = Flask(__name__)

# Load models (adjust paths to your saved models)
cnn_model = load_model('/content/drive/MyDrive/skinsensecnn.h5')  # Corrected path

# Instead of loading from a pickle file, define a function for recommendations
def get_recommendation(predicted_class):
    # Implement your recommendation logic here based on predicted_class
    # Example:
    if predicted_class == 'Acne':
        return "Consider using products containing salicylic acid or benzoyl peroxide."
    elif predicted_class == 'Eczema':
        return "Moisturize regularly and avoid harsh soaps or irritants."
    elif predicted_class == 'Melanoma':
        return "Consult a dermatologist immediately for further evaluation."
    else:
        return "Maintain a healthy skincare routine."

# Define class labels for CNN (update with your actual labels)
class_labels = ['Acne', 'Eczema', 'Melanoma', 'Normal']  # Example labels

# Preprocess image for CNN
def preprocess_image(image_data):
    # Decode base64 image
    img = Image.open(BytesIO(base64.b64decode(image_data.split(',')[1])))
    img = img.resize((224, 224))  # Resize to CNN input size
    img_array = np.array(img) / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array

# Route for analyzing skin and providing recommendations
@app.route('/analyze', methods=['POST'])
def analyze_skin():
    try:
        data = request.get_json()
        image_data = data['image']  # Base64 encoded image

        # Preprocess image
        img_array = preprocess_image(image_data)

        # Predict skin condition with CNN
        predictions = cnn_model.predict(img_array)
        predicted_class = class_labels[np.argmax(predictions[0])]
        confidence = float(predictions[0][np.argmax(predictions[0])])

        # Get recommendation using the function
        recommendation = get_recommendation(predicted_class) 

        return jsonify({
            'condition': predicted_class,
            'confidence': confidence,
            'recommendation': recommendation
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)