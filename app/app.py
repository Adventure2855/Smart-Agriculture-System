# Importing essential libraries and modules
from flask import Flask, render_template, request, redirect
from markupsafe import Markup
import numpy as np
import pandas as pd
from utils.disease import disease_dic
from utils.fertilizer import fertilizer_dic
import requests
import pickle
import io
import torch
from torchvision import transforms
from PIL import Image
from utils.model import ResNet9

# ==============================================================================================

# ------------------------- LOADING THE TRAINED MODELS -----------------------------------------

disease_classes = [
    'Apple___Apple_scab','Apple___Black_rot','Apple___Cedar_apple_rust','Apple___healthy',
    'Blueberry___healthy','Cherry_(including_sour)___Powdery_mildew','Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot','Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight','Corn_(maize)___healthy',
    'Grape___Black_rot','Grape___Esca_(Black_Measles)','Grape___Leaf_blight_(Isariopsis_Leaf_Spot)','Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)','Peach___Bacterial_spot','Peach___healthy',
    'Pepper,_bell___Bacterial_spot','Pepper,_bell___healthy',
    'Potato___Early_blight','Potato___Late_blight','Potato___healthy',
    'Raspberry___healthy','Soybean___healthy','Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch','Strawberry___healthy',
    'Tomato___Bacterial_spot','Tomato___Early_blight','Tomato___Late_blight',
    'Tomato___Leaf_Mold','Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite','Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus','Tomato___Tomato_mosaic_virus','Tomato___healthy'
]

disease_model_path = 'models/plant_disease_model.pth'
disease_model = ResNet9(3, len(disease_classes))
disease_model.load_state_dict(torch.load(disease_model_path, map_location=torch.device('cpu')))
disease_model.eval()

crop_recommendation_model_path = 'models/RandomForest.pkl'
crop_recommendation_model = pickle.load(open(crop_recommendation_model_path, 'rb'))

# ==============================================================================================

# 🌦️ WEATHER FUNCTIONS

def weather_fetch(city_name):
    api_key = "9774c2de81c25b05c3fa32435cfaa9e6"

    if not city_name:
        return None

    url = f"http://api.openweathermap.org/data/2.5/weather?q={city_name}&appid={api_key}&units=metric"

    try:
        response = requests.get(url)
        data = response.json()

        print("Weather API:", data)

        main_data = data.get("main")

        if main_data:
            temperature = main_data.get("temp")
            humidity = main_data.get("humidity")
            return temperature, humidity
        else:
            return None

    except Exception as e:
        print("Weather Error:", e)
        return None


def weather_forecast(city_name):
    api_key = "9774c2de81c25b05c3fa32435cfaa9e6"

    if not city_name:
        return None

    url = f"http://api.openweathermap.org/data/2.5/forecast?q={city_name}&appid={api_key}&units=metric"

    try:
        response = requests.get(url)
        data = response.json()

        forecast_data = []

        if response.status_code == 200 and "list" in data:
            for item in data["list"][:6]:
                forecast_data.append({
                    "temp": item["main"].get("temp"),
                    "humidity": item["main"].get("humidity"),
                    "weather": item["weather"][0].get("main"),
                    "time": item.get("dt_txt")
                })
            return forecast_data
        else:
            return None

    except Exception as e:
        print("Forecast Error:", e)
        return None

# ==============================================================================================

def predict_image(img, model=disease_model):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.ToTensor(),
    ])
    image = Image.open(io.BytesIO(img))
    img_t = transform(image)
    img_u = torch.unsqueeze(img_t, 0)

    yb = model(img_u)
    _, preds = torch.max(yb, dim=1)
    prediction = disease_classes[preds[0].item()]

    return prediction

# ==============================================================================================

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html', title='Harvestify - Home')

@app.route('/crop-recommend')
def crop_recommend():
    return render_template('crop.html', title='Harvestify - Crop Recommendation')

@app.route('/fertilizer')
def fertilizer_recommendation():
    return render_template('fertilizer.html', title='Harvestify - Fertilizer Suggestion')

# ================= WEATHER ROUTES (FIXED) =================

@app.route('/weather')
def weather_page():
    return render_template('weather.html', title='Harvestify - Weather')

@app.route('/weather-result', methods=['POST'])
def weather_result():
    city = request.form.get("city", "").strip()
    forecast = weather_forecast(city)

    return render_template('weather-result.html',
                           forecast=forecast,
                           city=city)

# ==============================================================================================

@app.route('/crop-predict', methods=['POST'])
def crop_prediction():
    title = 'Harvestify - Crop Recommendation'

    N = int(request.form['nitrogen'])
    P = int(request.form['phosphorous'])
    K = int(request.form['pottasium'])
    ph = float(request.form['ph'])
    rainfall = float(request.form['rainfall'])
    city = request.form.get("city", "").strip()

    weather = weather_fetch(city)
    forecast = weather_forecast(city)

    if weather is not None:
        temperature, humidity = weather

        data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        prediction = crop_recommendation_model.predict(data)[0]

        return render_template('crop-result.html',
                               prediction=prediction,
                               temp=temperature,
                               humidity=humidity,
                               forecast=forecast,
                               title=title)
    else:
        return render_template('try_again.html', title=title)

# ==============================================================================================

@app.route('/fertilizer-predict', methods=['POST'])
def fert_recommend():
    title = 'Harvestify - Fertilizer Suggestion'

    crop_name = request.form['cropname']
    N = int(request.form['nitrogen'])
    P = int(request.form['phosphorous'])
    K = int(request.form['pottasium'])

    df = pd.read_csv('app/Data/fertilizer.csv')

    nr = df[df['Crop'] == crop_name]['N'].iloc[0]
    pr = df[df['Crop'] == crop_name]['P'].iloc[0]
    kr = df[df['Crop'] == crop_name]['K'].iloc[0]

    n, p, k = nr - N, pr - P, kr - K

    temp = {abs(n): "N", abs(p): "P", abs(k): "K"}
    max_value = temp[max(temp.keys())]

    if max_value == "N":
        key = 'NHigh' if n < 0 else 'Nlow'
    elif max_value == "P":
        key = 'PHigh' if p < 0 else 'Plow'
    else:
        key = 'KHigh' if k < 0 else 'Klow'

    response = Markup(str(fertilizer_dic[key]))

    return render_template('fertilizer-result.html',
                           recommendation=response, title=title)

# ==============================================================================================

@app.route('/disease-predict', methods=['GET', 'POST'])
def disease_prediction():
    title = 'Harvestify - Disease Detection'

    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)

        file = request.files.get('file')
        if not file:
            return render_template('disease.html', title=title)

        try:
            img = file.read()
            prediction = predict_image(img)
            result = Markup(str(disease_dic[prediction]))

            return render_template('disease-result.html',
                                   prediction=result, title=title)
        except:
            return render_template('disease.html', title=title)

    return render_template('disease.html', title=title)

# ==============================================================================================

if __name__ == '__main__':
   app.run(host="0.0.0.0", port=5000)
    