from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

# Path to training images organized in subfolders (e.g., /train/normal, /train/abnormal)
train_dir = 'train'

# Preprocessing: rescales pixel values to [0, 1]
datagen = ImageDataGenerator(rescale=1./255)

# Data loader
train_data = datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    class_mode='binary',    # binary classification: normal vs abnormal
    batch_size=16
)

# Model architecture
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')  # binary output
])

# Compile the model
model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

# Train
model.fit(train_data, epochs=10)

# Save model
model.save('report_cnn_model.h5')
