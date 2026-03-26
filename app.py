from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import cv2
import base64
import io
from PIL import Image

app = Flask(__name__)

print("Chargement du modèle...")
model = tf.keras.models.load_model('deepfake_detector_final.keras')
print("Modèle chargé !")

def get_gradcam(img_array):
    try:
        img_exp = np.expand_dims(img_array, axis=0).astype(np.float32)
        img_tensor = tf.constant(img_exp)

        last_conv = model.get_layer('conv2d_5')
        feature_model = tf.keras.models.Model(
            inputs=model.input,
            outputs=[last_conv.output, model.output]
        )

        with tf.GradientTape() as tape:
            tape.watch(img_tensor)
            conv_out, preds = feature_model(img_tensor, training=False)
            tape.watch(conv_out)
            loss = preds[:, 0]

        grads = tape.gradient(loss, conv_out)

        if grads is None:
            return (img_array * 255).astype(np.uint8)

        pooled  = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = conv_out[0] @ pooled[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0)
        max_val = tf.math.reduce_max(heatmap)
        if max_val == 0:
            return (img_array * 255).astype(np.uint8)
        heatmap = heatmap / (max_val + 1e-8)
        heatmap = heatmap.numpy()
        heatmap = cv2.resize(heatmap, (32, 32))
        heatmap_col = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        heatmap_col = cv2.cvtColor(heatmap_col, cv2.COLOR_BGR2RGB)
        superimposed = heatmap_col * 0.4 + img_array * 255 * 0.6
        superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)
        return superimposed
    except Exception as e:
        print(f"Grad-CAM error: {e}")
        return (img_array * 255).astype(np.uint8)

def image_to_base64(img_array):
    img = Image.fromarray(img_array.astype(np.uint8))
    img = img.resize((224, 224), Image.NEAREST)
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        file = request.files['image']
        img = Image.open(file.stream).convert('RGB')
        img_original = np.array(img)
        img_resized  = img.resize((32, 32))
        img_array    = np.array(img_resized) / 255.0
        img_exp      = np.expand_dims(img_array, axis=0).astype(np.float32)

        pred  = model.predict(img_exp, verbose=0)[0][0]
        label = 'FAKE' if pred < 0.5 else 'REAL'
        conf  = float((1 - pred) if pred < 0.5 else pred)

        gradcam = get_gradcam(img_array)

        img_display = img.resize((224, 224))
        img_display_array = np.array(img_display)

        return jsonify({
            'label'     : label,
            'confidence': round(conf * 100, 1),
            'score'     : round(float(pred), 4),
            'original'  : image_to_base64(img_display_array),
            'gradcam'   : image_to_base64(gradcam)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=False)