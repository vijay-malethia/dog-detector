import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image_dataset_from_directory

# ✅ Load dataset (works even with small number of images)
train_ds = image_dataset_from_directory(
    "data",
    image_size=(180, 180),
    batch_size=1
)

# ✅ Manual train/validation split (since dataset is tiny)
val_size = int(0.5 * len(train_ds))
val_ds = train_ds.take(val_size)
train_ds = train_ds.skip(val_size)

# ✅ Improve performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ✅ Build model
model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(180, 180, 3)),
    layers.Conv2D(16, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

# ✅ Compile model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

tf.config.run_functions_eagerly(True)  # helps debug

# ✅ Train (tiny dataset, just to test pipeline)
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=3
)

# ✅ Save model
model.save("model/dog_detector_model")
print("✅ Model saved in 'model/dog_detector_model'")
