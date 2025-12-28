from functools import wraps
from flask import Flask,render_template,request,redirect,session,url_for,jsonify
import operator
import cv2
from flask_cors import CORS
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
from passlib.hash import  pbkdf2_sha256
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense

import os
from werkzeug.utils import secure_filename
import pymongo
import json
import base64
from os.path import join, dirname
from dotenv import load_dotenv
featuresDataFile = open('./static/data/features.json')
featuresData = json.load(featuresDataFile)
teamMembersDataFile = open('./static/data/teammembers.json')
teamMembersData = json.load(teamMembersDataFile)
handpositionsDataFile = open('./static/data/handpositions.json')
handpositionsData = json.load(handpositionsDataFile)


dotenv_path = join(dirname(__file__), '.env')
load_dotenv(dotenv_path)

mongoDB=pymongo.MongoClient(os.environ.get('MONGODB_URL'))
db=mongoDB['Radiology_Assistant']
account=db.Account

app = Flask(__name__,template_folder="templates") # initializing a flask app
SECRET_KEY = os.environ.get("SECRET_KEY")
app.secret_key=SECRET_KEY
CORS(app)
# Loading the model
model=load_model('gesture.h5')
print("Loaded model from disk")

@app.route('/')# route to display the home page
def home():
    if(session):
        return render_template('home.html',data=session['user'],loggedIn=session['logged_in'],show=True,features=featuresData['features'],teammembers=teamMembersData['teammembers'])#rendering the home page
    else:
        return render_template('home.html',loggedIn=False,show=True,features=featuresData['features'],teammembers=teamMembersData['teammembers'])
    
def login_required(f):
    @wraps(f)
    def wrap(*args, **kwargs):
        if('logged_in' in session):
            return f(*args, **kwargs)
        else:
            return redirect('/')
    return wrap


def start_session(userInfo):
    del userInfo['_id']
    del userInfo['password']
    session['logged_in']=True
    session['user']=userInfo
    return redirect(url_for('home'))

@app.route('/login/',methods=['POST','GET'])
def login():
    if request.method=="GET":
        if(session and session['logged_in']):
            return redirect(url_for('home'))
        return render_template('login.html')
    if request.method=="POST":
        email=request.form.get("email")
        password=request.form.get("password")
        if(account.find_one({"email":email})):
            user=account.find_one({"email":email})
            if(user and pbkdf2_sha256.verify(password,user['password'])):
                return start_session(user)
            else:
                return render_template('login.html',loginMessage="Password is incorrect",show=True)
        return render_template('login.html',loginMessage='Sorry, user with this email id does not exist',show=True)
    else:
        return render_template('login.html',loginMessage='Sign In Failed!',show=True)
    
@app.route('/signup/',methods=['POST','GET'])
def signup():
    if request.method=="GET":
        if(session and session['logged_in']):
            return redirect(url_for('home'))
        return render_template('signup.html')   
    if request.method=="POST":
        userInfo={
        "name":request.form.get('name'),
        "email":request.form.get('email'),
        "password":request.form.get('password'),
        }
        userInfo['password']=pbkdf2_sha256.hash(userInfo['password'])
        if(account.find_one({"email":userInfo['email']})):
            return render_template('signup.html',signupMessage='Sorry,user with this email already exist',show=True)
        if(account.insert_one(userInfo)):
            return render_template('login.html',signupSuccess='Your account has been registered! Please log in',show=True)
    else:
        return render_template("signup.html",signupMessage='signup failed',show=True)
    
@app.route('/logout/',methods=["GET"])
def logout():
    if request.method=="GET":
        session.clear()
    return redirect(url_for('login'))

@app.route('/launch/',methods=['GET','POST'])# routes to the index html
@login_required
def launch():
    return render_template("launch.html",data=session['user'],loggedIn=session['logged_in'],show=False,handpositions=handpositionsData['handpositions'])

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'POST':
        # File upload handling
        f = request.files['image']
        basepath = os.path.dirname(__file__)
        upload_path = os.path.join(basepath, 'uploads')
        os.makedirs(upload_path, exist_ok=True)
        file_path = os.path.join(upload_path, secure_filename(f.filename))
        f.save(file_path)

        # Load the uploaded image
        image = cv2.imread(file_path)

        # Open webcam for gesture prediction
        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Flip and define ROI
            frame = cv2.flip(frame, 1)
            x1 = int(0.5 * frame.shape[1])
            y1 = 10
            x2 = frame.shape[1] - 10
            y2 = int(0.5 * frame.shape[1])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

            # Extract and preprocess ROI
            roi = frame[y1:y2, x1:x2]
            roi = cv2.resize(roi, (64, 64))
            roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            _, test_image = cv2.threshold(roi, 120, 255, cv2.THRESH_BINARY)

            # Predict gesture
            test_image = test_image.reshape(1, 64, 64, 1)
            result = model.predict(test_image)

            prediction = {
                'ZERO': result[0][0],
                'ONE': result[0][1],
                'TWO': result[0][2],
                'THREE': result[0][3],
                'FOUR': result[0][4],
                'FIVE': result[0][5]
            }
            prediction = sorted(prediction.items(), key=operator.itemgetter(1), reverse=True)

            # Display prediction on the frame
            cv2.putText(frame, prediction[0][0], (10, 120), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 255), 1)

            # Process the uploaded image based on prediction
            transformed_image = image.copy()

            if prediction[0][0] == 'ONE':
                transformed_image = cv2.resize(transformed_image, (200, 200))
            elif prediction[0][0] == 'ZERO':
                cv2.rectangle(transformed_image, (480, 170), (650, 420), (0, 0, 255), 2)
            elif prediction[0][0] == 'TWO':
                (h, w, d) = transformed_image.shape
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, -45, 1.0)
                transformed_image = cv2.warpAffine(transformed_image, M, (w, h))
            elif prediction[0][0] == 'THREE':
                transformed_image = cv2.GaussianBlur(transformed_image, (21, 21), 0)
            elif prediction[0][0] == 'FOUR':
                transformed_image = cv2.resize(transformed_image, (400, 400))
            elif prediction[0][0] == 'FIVE':
                transformed_image = cv2.cvtColor(transformed_image, cv2.COLOR_BGR2GRAY)

            # Show the single transformed image window
            cv2.imshow("Transformed Image", transformed_image)

            # Show the webcam frame with prediction
            cv2.imshow("Frame", frame)

            # Check for exit condition
            key = cv2.waitKey(10) & 0xFF
            if key == 27:  # ESC key to exit
                break

        cap.release()
        cv2.destroyAllWindows()

        # Encode the processed image (optional)
        _, buffer = cv2.imencode('.jpg', transformed_image)
        encoded_image = base64.b64encode(buffer).decode('utf-8')

        return jsonify({'image': f'data:image/jpeg;base64,{encoded_image}'})

if __name__ == '__main__':
    app.run(debug=True)
