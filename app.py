from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from ultralytics import YOLO
import os
import uuid
import sqlite3
import cv2
import numpy as np

app = Flask(__name__)
app.secret_key = 'secretkey'

# Folders
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'
app.config['DATABASE'] = 'users.db'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

# Load YOLO model
model = YOLO('best.pt')


# ====================
# Database Functions
# ====================
def init_db():
    conn = sqlite3.connect(app.config['DATABASE'])
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()


def get_user(username):
    conn = sqlite3.connect(app.config['DATABASE'])
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
    user = cursor.fetchone()
    conn.close()
    return user


def add_user(username, password):
    conn = sqlite3.connect(app.config['DATABASE'])
    cursor = conn.cursor()
    hashed_pw = generate_password_hash(password)
    cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, hashed_pw))
    conn.commit()
    conn.close()


# ====================
# Routes
# ====================

# HOME PAGE
@app.route('/')
@app.route('/home')
def home():
    return render_template("home.html")


# LOGIN PAGE
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = get_user(username)
        if user and check_password_hash(user[2], password):  # user[2] = password
            session['user'] = username
            flash('Login successful!', 'success')
            return redirect(url_for('index'))
        else:
            flash('Invalid credentials', 'danger')
            return redirect(url_for('login'))
    return render_template('login.html')


# REGISTER PAGE
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        confirm_password = request.form['confirm_password']

        if password != confirm_password:
            flash("Passwords do not match", 'danger')
            return redirect(url_for('register'))

        if get_user(username):
            flash("Username already exists", 'danger')
            return redirect(url_for('register'))

        add_user(username, password)
        flash("Registration successful. Please log in.", 'success')
        return redirect(url_for('login'))
    return render_template('register.html')


# LOGOUT
@app.route('/logout')
def logout():
    session.pop('user', None)
    flash("Logged out successfully", 'info')
    return redirect(url_for('home'))


# DETECTION PAGE
@app.route('/index', methods=['GET', 'POST'])
def index():
    if 'user' not in session:
        flash("Please login to access detection", "warning")
        return redirect(url_for('login'))

    if request.method == 'POST':
        if 'image' not in request.files:
            flash('No image file selected', 'warning')
            return redirect(request.url)
        file = request.files['image']
        if file.filename == '':
            flash('No image selected', 'warning')
            return redirect(request.url)

        if file:
            filename = str(uuid.uuid4()) + ".jpg"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            results = model(filepath)
            result_image_path = os.path.join(app.config['RESULT_FOLDER'], filename)

            # Save YOLO output using OpenCV
            result_img = results[0].plot()  # returns np.array
            cv2.imwrite(result_image_path, cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR))

            prediction_data = results[0].boxes.data.cpu().numpy()
            classes = results[0].names
            parsed_preds = []

            for pred in prediction_data:
                x1, y1, x2, y2, conf, cls = pred
                parsed_preds.append({
                    "class": classes[int(cls)],
                    "confidence": round(float(conf) * 100, 2)
                })

            return render_template("index.html", uploaded=True,
                                   original=url_for('static', filename='uploads/' + filename),
                                   result=url_for('static', filename='results/' + filename),
                                   predictions=parsed_preds)

    return render_template("index.html", uploaded=False)


# CHARTS PAGE
@app.route('/charts')
def charts():
    if 'user' not in session:
        flash("Please login first", "warning")
        return redirect(url_for('login'))
    return render_template('charts.html')


# PERFORMANCE PAGE
@app.route('/performance')
def performance():
    if 'user' not in session:
        flash("Please login first", "warning")
        return redirect(url_for('login'))
    return render_template('performance.html')


# RUN
if __name__ == '__main__':
    init_db()  # Initialize DB at startup
    app.run(debug=True)
