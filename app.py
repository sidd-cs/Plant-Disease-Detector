from flask import Flask, render_template, request, jsonify
import numpy as np
import cv2
from keras.models import load_model
import tensorflow as tf
import os

app = Flask(__name__)

# Loading the Model
model = load_model('plant_disease_model.h5')

# Name of Classes
CLASS_NAMES = ('Tomato-Bacterial_spot', 'Potato-Barly blight', 'Corn-Common_rust')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/docs')
def docs():
    return render_template('docs.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Check if file is present in the request
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read and decode the image
        file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
        opencv_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if opencv_image is None:
            return jsonify({'error': 'Invalid image file'}), 400
        
        # Store original shape
        original_shape = opencv_image.shape
        
        # Resize the image
        opencv_image = cv2.resize(opencv_image, (256, 256))
        
        # Convert image to 4 Dimension
        opencv_image = opencv_image.reshape(1, 256, 256, 3)
        
        # Make Prediction
        Y_pred = model.predict(opencv_image, verbose=0)
        predicted_class_idx = np.argmax(Y_pred)
        result = CLASS_NAMES[predicted_class_idx]
        confidence = float(Y_pred[0][predicted_class_idx])
        
        # Format the result
        plant_type = result.split('-')[0]
        disease = result.split('-')[1]
        
        return jsonify({
            'success': True,
            'result': f'This is {plant_type} leaf with {disease}',
            'plant_type': plant_type,
            'disease': disease,
            'confidence': round(confidence * 100, 2),
            'original_shape': original_shape
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8000)

