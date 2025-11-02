import tensorflow as tf

# ✅ Load your saved model
model = tf.keras.models.load_model("model/dog_detector_model")

# ✅ Convert the model to TensorFlow Lite format
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# ✅ Save the .tflite model
with open("model/dog_detector_model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Conversion successful! Saved as 'model/dog_detector_model.tflite'")
