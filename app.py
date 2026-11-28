import os
import time
import json
import base64
import io
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template

try:
    from PIL import Image
    pillow_available = True
except ImportError:
    pillow_available = False

try:
    from flask_cors import CORS
    cors_available = True
except ImportError:
    cors_available = False

# Initialize Flask application
app = Flask(__name__, template_folder='templates', static_folder='static')
if cors_available:
    CORS(app)

# Load trained MNIST CNN model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'saved_model', 'mnist_cnn.keras')

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Trained model file not found at: {MODEL_PATH}. "
        "Please ensure 'mnist_cnn.keras' exists in the 'saved_model' directory."
    )

print(f"Loading MNIST CNN model from: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully into memory.")

# Warm-up model to compile execution graph
_warmup_input = np.zeros((1, 28, 28, 1), dtype=np.float32)
_ = model(_warmup_input, training=False)
print("Model warmup complete. API is ready to serve requests.")

# Load pre-extracted MNIST samples for quick testing if available
SAMPLES_FILE = os.path.join(BASE_DIR, 'mnist_samples.json')
sample_digits_cache = {}
if os.path.exists(SAMPLES_FILE):
    try:
        with open(SAMPLES_FILE, 'r') as f:
            sample_digits_cache = json.load(f)
    except Exception as e:
        print(f"Note: Could not preload mnist_samples.json: {e}")


def preprocess_base64_image(raw_base64_string):
    """
    Standard MNIST Preprocessing for Base64 image uploads:
    1. Decode base64 PNG/JPEG
    2. Convert to Grayscale
    3. Invert if background is white (so bg is black 0, strokes are white 255)
    4. Detect bounding box and crop empty margins
    5. Resize to fit 20x20 box preserving aspect ratio
    6. Center in 28x28 frame via Center of Mass (Centroid)
    7. Normalize to [0.0, 1.0]
    """
    if not pillow_available:
        raise RuntimeError("Pillow is required for server-side image processing.")

    if ',' in raw_base64_string:
        raw_base64_string = raw_base64_string.split(',', 1)[1]

    image_bytes = base64.b64decode(raw_base64_string)
    pil_img = Image.open(io.BytesIO(image_bytes)).convert('L')
    arr = np.array(pil_img, dtype=np.float32)

    # Invert if the border is predominantly light/white
    border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if np.mean(border_pixels) > 127.5:
        arr = 255.0 - arr

    # Detect bounding box of stroke pixels
    coords = np.argwhere(arr > 25.0)
    if len(coords) == 0:
        return np.zeros((1, 28, 28, 1), dtype=np.float32)

    min_y, min_x = coords.min(axis=0)
    max_y, max_x = coords.max(axis=0)
    box_w = max_x - min_x + 1
    box_h = max_y - min_y + 1

    # Scale to 20x20 preserving aspect ratio
    if box_w > box_h:
        scaled_w = 20
        scaled_h = max(1, int(round((box_h / box_w) * 20)))
    else:
        scaled_h = 20
        scaled_w = max(1, int(round((box_w / box_h) * 20)))

    crop = arr[min_y:max_y+1, min_x:max_x+1]
    pil_crop = Image.fromarray(crop.astype(np.uint8)).resize((scaled_w, scaled_h), Image.Resampling.BILINEAR)

    # Place in initial 28x28 canvas
    temp = np.zeros((28, 28), dtype=np.float32)
    off_x = (28 - scaled_w) // 2
    off_y = (28 - scaled_h) // 2
    temp[off_y:off_y+scaled_h, off_x:off_x+scaled_w] = np.array(pil_crop, dtype=np.float32)

    # Compute Center of Mass
    total_mass = np.sum(temp)
    if total_mass > 0:
        y_indices, x_indices = np.indices(temp.shape)
        cy = np.sum(y_indices * temp) / total_mass
        cx = np.sum(x_indices * temp) / total_mass
        shift_y = int(np.round(13.5 - cy))
        shift_x = int(np.round(13.5 - cx))
        shift_y = max(-4, min(4, shift_y))
        shift_x = max(-4, min(4, shift_x))

        shifted = np.zeros((28, 28), dtype=np.float32)
        for y in range(28):
            src_y = y - shift_y
            if 0 <= src_y < 28:
                for x in range(28):
                    src_x = x - shift_x
                    if 0 <= src_x < 28:
                        shifted[y, x] = temp[src_y, src_x]
        final_img = shifted
    else:
        final_img = temp

    normalized = np.clip(final_img, 0.0, 255.0) / 255.0
    return normalized.reshape(1, 28, 28, 1)


@app.route('/', methods=['GET'])
def root():
    """
    Root endpoint:
    - Serves interactive frontend dashboard (index.html) for web browsers and default requests.
    - If requested with Accept: application/json or ?format=json, returns JSON API specification.
    """
    if request.headers.get('Accept') == 'application/json' or request.args.get('format') == 'json':
        return jsonify({
            'name': 'MNIST AI - Handwritten Digit Recognition API',
            'status': 'online',
            'version': '2.0.0',
            'framework': 'TensorFlow / Keras 3',
            'model': 'CNN (mnist_cnn.keras)',
            'endpoints': {
                'GET /': 'Interactive Frontend (HTML) or API metadata (JSON)',
                'GET /health': 'Health check and model status',
                'POST /predict': 'Predict handwritten digit from 28x28 image array or base64',
                'GET /api/samples': 'Retrieve verified MNIST test sample images (digits 0-9)'
            },
            'input_specification': {
                'endpoint': '/predict',
                'method': 'POST',
                'content_type': 'application/json',
                'body_schema': {
                    'image': '28x28 2D list of pixel values (0.0-1.0 or 0-255), 784-element 1D list, or base64 data URI'
                }
            }
        }), 200

    return render_template('index.html')


@app.route('/api', methods=['GET'])
def api_info():
    """
    Explicit JSON documentation route for API clients.
    """
    return jsonify({
        'name': 'MNIST AI - Handwritten Digit Recognition API',
        'status': 'online',
        'version': '2.0.0',
        'framework': 'TensorFlow / Keras 3',
        'model': 'CNN (mnist_cnn.keras)',
        'endpoints': {
            'GET /': 'Interactive Frontend',
            'GET /api': 'API documentation (this route)',
            'GET /health': 'Health check and model status',
            'POST /predict': 'Predict handwritten digit',
            'GET /api/samples': 'MNIST test samples (digits 0-9)'
        }
    }), 200


@app.route('/health', methods=['GET'])
def health():
    """
    Health check endpoint: Returns service health status and model availability.
    """
    return jsonify({
        'status': 'ok',
        'model': 'mnist_cnn',
        'model_loaded': model is not None,
        'framework': 'TensorFlow / Keras 3'
    }), 200


@app.route('/api/samples', methods=['GET'])
def get_samples():
    """
    Returns verified MNIST test sample digits (0-9) as JSON.
    """
    return jsonify({
        'status': 'ok',
        'samples': sample_digits_cache
    }), 200


@app.route('/predict', methods=['POST'])
def predict():
    """
    Prediction endpoint:
    Accepts:
      - 28x28 2D list of numbers (normalized 0.0-1.0 or 0-255)
      - 784-element 1D list of numbers
      - Base64 image string (data:image/png;base64,... or raw base64)
    Runs CNN inference and returns predicted digit, confidence, all 10 class probabilities, and latency.
    """
    # 1. Validate Content-Type
    if not request.is_json:
        return jsonify({
            'error': 'Bad Request',
            'message': 'Content-Type must be application/json'
        }), 400

    # 2. Parse JSON payload
    data = request.get_json(silent=True)
    if data is None or 'image' not in data:
        return jsonify({
            'error': 'Bad Request',
            'message': "Missing 'image' field in JSON request body."
        }), 400

    raw_image = data['image']

    # 3. Handle Base64 image input
    if isinstance(raw_image, str):
        try:
            img = preprocess_base64_image(raw_image)
        except Exception as e:
            return jsonify({
                'error': 'Bad Request',
                'message': f"Failed to process base64 image: {str(e)}"
            }), 400
    else:
        # 4. Handle Numeric Array input (28x28 2D or 784 1D)
        try:
            img_array = np.array(raw_image, dtype=np.float32)
        except (ValueError, TypeError) as e:
            return jsonify({
                'error': 'Bad Request',
                'message': f"Invalid image data: could not parse numeric values. Details: {str(e)}"
            }), 400

        # Check for NaN or Infinite values
        if np.isnan(img_array).any() or np.isinf(img_array).any():
            return jsonify({
                'error': 'Bad Request',
                'message': 'Image data contains NaN or Infinite values.'
            }), 400

        # Validate total pixel count
        if img_array.size != 784:
            return jsonify({
                'error': 'Bad Request',
                'message': (
                    f"Invalid image dimensions. Expected 28x28 (784 pixels), "
                    f"but received array with size {img_array.size} and shape {list(img_array.shape)}."
                )
            }), 400

        try:
            img = img_array.reshape(1, 28, 28, 1)
        except ValueError as e:
            return jsonify({
                'error': 'Bad Request',
                'message': f"Could not reshape input to (1, 28, 28, 1): {str(e)}"
            }), 400

        # 5. Normalization: Only divide by 255 if values are in [0, 255] range.
        # If already normalized in [0.0, 1.0], keep as is (prevents double normalization).
        if np.max(img) > 1.0:
            img = img / 255.0

    # 6. Execute CNN inference and benchmark latency
    start_time = time.perf_counter()
    probs_tensor = model(img, training=False)
    probs = probs_tensor.numpy()[0]
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    prediction = int(np.argmax(probs))
    confidence = float(np.max(probs))
    all_probs = [round(float(p), 4) for p in probs]

    return jsonify({
        'prediction': prediction,
        'confidence': round(confidence, 4),
        'all_probs': all_probs,
        'inference_ms': round(elapsed_ms, 2)
    }), 200


@app.errorhandler(400)
def handle_bad_request(e):
    return jsonify({
        'error': 'Bad Request',
        'message': getattr(e, 'description', str(e))
    }), 400


@app.errorhandler(404)
def handle_not_found(e):
    return jsonify({
        'error': 'Not Found',
        'message': 'The requested URL was not found on this server.',
        'available_endpoints': ['GET /', 'GET /health', 'POST /predict', 'GET /api/samples']
    }), 404


@app.errorhandler(405)
def handle_method_not_allowed(e):
    return jsonify({
        'error': 'Method Not Allowed',
        'message': f"The HTTP method {request.method} is not allowed for the requested URL."
    }), 405


@app.errorhandler(500)
def handle_internal_server_error(e):
    return jsonify({
        'error': 'Internal Server Error',
        'message': 'An unexpected error occurred during request processing.'
    }), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug_mode = os.environ.get('FLASK_DEBUG', 'false').lower() == 'true'
    print(f"Starting Flask server on http://0.0.0.0:{port} (debug={debug_mode})")
    app.run(host='0.0.0.0', port=port, debug=debug_mode)
