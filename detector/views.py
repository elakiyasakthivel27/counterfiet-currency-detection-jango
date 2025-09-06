from django.shortcuts import render
from django.core.files.storage import default_storage
from django.conf import settings
import os
from keras.models import load_model
from PIL import Image
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load the Keras model once when the server starts
MODEL_PATH = os.path.join(settings.BASE_DIR, 'currency_model_29.4.keras')
currency_model = load_model(MODEL_PATH)
IMAGE_WIDTH, IMAGE_HEIGHT = 224, 224  # Adjust if needed

# Path to your test data directory
# TEST_PATH = r"C:\Users\elaki\Downloads\Indian_Currency_Dataset\archive\Indian Currency Dataset\test"

def predict_currency(image_path):
    img = Image.open(image_path).convert('RGB')
    img = img.resize((IMAGE_WIDTH, IMAGE_HEIGHT))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    result = currency_model.predict(img_array)
    prediction = "Real Currency" if result[0][0] > 0.5 else "Fake Currency"
    return prediction

def get_test_metrics():
    test_datagen = ImageDataGenerator(rescale=1./255)
    test_generator = test_datagen.flow_from_directory(
        TEST_PATH,
        target_size=(IMAGE_WIDTH, IMAGE_HEIGHT),
        batch_size=32,
        class_mode='binary',
        shuffle=False
    )
    test_generator.reset()
    y_pred = (currency_model.predict(test_generator) > 0.5).astype("int32")
    y_true = np.array(test_generator.labels)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro')
    recall = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')
    return accuracy, precision, recall, f1

def currency_predict_view(request):
    result = None
    file_url = None
    file_name = None
    file_size = None
    accuracy = precision = recall = f1 = None
    if request.method == 'POST' and request.FILES.get('currency_image'):
        img_file = request.FILES['currency_image']
        file_path = default_storage.save(img_file.name, img_file)
        abs_path = os.path.join(settings.MEDIA_ROOT, file_path)
        result = predict_currency(abs_path)
        file_url = settings.MEDIA_URL + file_path
        file_name = img_file.name
        file_size = round(img_file.size / 1024, 1)  # KB
        # accuracy, precision, recall, f1 = get_test_metrics()
    return render(request, 'detector/currency_predict.html', {
        'result': result,
        'file_url': file_url,
        'file_name': file_name,
        'file_size': file_size,
        # 'accuracy': accuracy,
        # 'precision': precision,
        # 'recall': recall,
        # 'f1': f1,
    })
