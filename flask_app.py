import os
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash
import torch
import numpy as np
import pandas as pd
from werkzeug.utils import secure_filename
import requests
import glob

# Import your prediction utilities
from src.models.ecg_cnn import ECGCNN, ECGLSTM
from src.utils.model_utils import ModelSaver

app = Flask(__name__)
app.secret_key = 'your-very-secure-secret'

UPLOAD_FOLDER = './uploads'
MODEL_FOLDER = './saved_models'
ALLOWED_EXTENSIONS = {'csv', 'npy'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Utility: list .pth models
def list_models():
    files = []
    for fname in os.listdir(MODEL_FOLDER):
        if fname.endswith('.pth'):
            files.append(fname)
    return sorted(files)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model(model_path, device):
    saver = ModelSaver(MODEL_FOLDER)
    model_data = torch.load(model_path, map_location=device)
    model_type = model_data.get('model_type', 'cnn')
    num_classes = len(model_data.get('class_names', []))
    input_length = model_data.get('input_length', 1000)
    if model_type == 'cnn':
        model = ECGCNN(input_length=input_length, num_classes=num_classes)
    else:
        model = ECGLSTM(input_size=12, num_classes=num_classes)
    model.load_state_dict(model_data['model_state_dict'])
    model = model.to(device).eval()
    class_names = model_data.get('class_names', [])
    return model, class_names, input_length

def ecg_file_to_array(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    if ext == '.csv':
        # Try to infer header automatically and take only numeric columns
        df = pd.read_csv(filepath, dtype=str)
        # Drop non-numeric columns (like id, timestamp etc)
        numeric_df = df.apply(pd.to_numeric, errors='coerce')
        numeric_df = numeric_df.dropna(axis=1, how='all') # remove empty cols
        if numeric_df.shape[1] == 0:
            raise ValueError("No numeric data columns found in the uploaded CSV. Please check your file format.")
        arr = numeric_df.values.astype(np.float32)
        return arr
    elif ext == '.npy':
        arr = np.load(filepath)
        return arr.astype(np.float32)
    else:
        raise ValueError('Unsupported file type')

def preprocess_signal(arr, input_length):
    """
    Reshape ECG data for model input. Accepts vectors (any dimension),
    replicates to 12 leads or pads/crops/truncates as necessary.
    Output: (12, input_length) float32
    """
    arr = np.asarray(arr)
    # If 1D: treat as a single lead, tile
    if arr.ndim == 1:
        arr = np.tile(arr[None, :], (12, 1))
    elif arr.ndim == 2:
        if arr.shape[0] == 12:
            pass  # already (12, L)
        elif arr.shape[1] == 12:
            arr = arr.T  # (L, 12) -> (12, L)
        elif arr.shape[0] == 1:
            arr = np.tile(arr, (12, 1))  # (1, L) -> (12, L)
        elif arr.shape[1] == 1:
            arr = np.tile(arr.T, (12, 1))  # (L, 1) -> (12, L)
        elif arr.shape[0] < 12:
            arr = np.pad(arr, ((0, 12 - arr.shape[0]), (0, 0)), 'constant')
        elif arr.shape[1] < 12:
            arr = np.pad(arr, ((0, 0), (0, 12 - arr.shape[1])), 'constant')
        elif arr.shape[0] > 12:
            arr = arr[:12, :]
        elif arr.shape[1] > 12:
            arr = arr[:, :12]
    else:
        raise ValueError("Could not interpret ECG file shape. Expected a 1D or 2D array.")
    # Crop or pad time axis
    if arr.shape[1] >= input_length:
        arr = arr[:, :input_length]
    else:
        arr = np.pad(arr, ((0, 0), (0, input_length - arr.shape[1])), 'constant')
    return arr.astype(np.float32)

def predict_ecg(model, arr, device):
    x = torch.tensor(arr[None, :, :], dtype=torch.float32, device=device)
    with torch.no_grad():
        out = model(x)
        out = out.cpu().numpy()[0]
    return out

# Mapping for short code to full form
diagnosis_map = {
    "MI": "Myocardial Infarction",
    "NORM": "Normal ECG",
    "STTC": "ST/T Changes",
    "HYP": "Hypertrophy",
    "CD": "Conduction Disturbance"
}

GEMINI_API_KEY = "AIzaSyCyLdKKrYYJRSLci8lDVkJiUbyQGkt3CuM"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key=" + GEMINI_API_KEY

def summarize_with_gemini(top3, preds):
    diag_lines = [f"{short} ({longname}): {score*100:.1f}%" for short, longname, score in top3]
    all_diags = "\n".join(diag_lines)
    prompt = (
        "Here are the diagnostic probabilities for a patient's ECG scan (as given by an AI model):\n"
        f"{all_diags}\n"
        "Summarize these as a crisp clinical report: (1) Say which diagnoses are most likely and their risk, (2) Give clear recommendations for immediate action if a serious issue (like MI) is present (hospitalization, medicines if relevant),\n"
        "and (3) If nothing serious, advise on healthy next steps. Be concise, as for a doctor's letter, and do not repeat the values directly. Use clear language."
    )
    data = {"contents":[{"parts":[{"text":prompt}]}]}
    try:
        resp = requests.post(GEMINI_URL, json=data, timeout=15)
        resp.raise_for_status()
        res = resp.json()
        # Extract the Gemini text result (may adjust, depending on structure)
        ai_report = res['candidates'][0]['content']['parts'][0]['text']
        return ai_report
    except Exception as e:
        return "(AI summary unavailable: %s)" % str(e)

def find_record_pairs(directory, suffix):
    "Return list of base names (without extension) for valid pairs. Suffix is '_lr' or '_hr'."
    base_paths = glob.glob(os.path.join(directory, f'*{suffix}.hea'))
    pairs = []
    for hea_path in base_paths:
        dat_path = os.path.splitext(hea_path)[0] + '.dat'
        if os.path.exists(dat_path):
            # Just the file's base name
            pairs.append(os.path.basename(os.path.splitext(hea_path)[0]))
    return sorted(pairs)

@app.route('/', methods=['GET'])
def index():
    models = list_models()
    # Scan for 100 Hz and 500 Hz record pairs
    records100 = find_record_pairs('DATA/records100', '_lr')
    records500 = find_record_pairs('DATA/records500', '_hr')
    return render_template('index.html', models=models, records100=records100, records500=records500)

@app.route('/predict', methods=['POST'])
def predict():
    notes = request.form.get('notes', '').strip()
    model_name = request.form['model_name']
    model_path = os.path.join(MODEL_FOLDER, model_name)
    sel_100 = request.form.get('record100')
    sel_500 = request.form.get('record500')
    # If a dropdown selection is made, prefer that and auto-find the files.
    if sel_100 or sel_500:
        if sel_100:
            freq_name = '100 Hz'
            # Find the record in the dataset
            record_path = None
            for subdir in ['00000', '01000', '02000', '03000', '04000', '05000', '06000', '07000', '08000', '09000', '10000', '11000', '12000', '13000', '14000', '15000', '16000', '17000', '18000', '19000', '20000', '21000']:
                hea_path = os.path.join('DATA', 'records100', subdir, f'{sel_100}_lr.hea')
                dat_path = os.path.join('DATA', 'records100', subdir, f'{sel_100}_lr.dat')
                if os.path.exists(hea_path) and os.path.exists(dat_path):
                    record_path = os.path.join('DATA', 'records100', subdir, sel_100)
                    break
        else:
            freq_name = '500 Hz'
            # Find the record in the dataset
            record_path = None
            for subdir in ['00000', '01000', '02000', '03000', '04000', '05000', '06000', '07000', '08000', '09000', '10000', '11000', '12000', '13000', '14000', '15000', '16000', '17000', '18000', '19000', '20000', '21000']:
                hea_path = os.path.join('DATA', 'records500', subdir, f'{sel_500}_hr.hea')
                dat_path = os.path.join('DATA', 'records500', subdir, f'{sel_500}_hr.dat')
                if os.path.exists(hea_path) and os.path.exists(dat_path):
                    record_path = os.path.join('DATA', 'records500', subdir, sel_500)
                    break
        
        if not record_path:
            flash(f"Selected record not found in dataset")
            return redirect(url_for('index'))
            
        import wfdb
        try:
            signal, meta = wfdb.rdsamp(record_path)
            age = str(meta.get('age', '')) if 'age' in meta else ''
            sex = str(meta.get('sex', '')) if 'sex' in meta else ''
            patient_id = meta.get('record_name', '')
        except Exception as e:
            flash(f"Error reading WFDB files: {e}")
            return redirect(url_for('index'))
        arr = signal.T
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model, class_names, input_length = load_model(model_path, device)
        try:
            arr = preprocess_signal(arr, input_length)
            preds = predict_ecg(model, arr, device)
            decoded = [(cls, diagnosis_map.get(cls, cls), float(score)) for cls, score in zip(class_names, preds)]
            top3 = sorted(decoded, key=lambda x: -x[2])[:3]
            ai_report = summarize_with_gemini(top3, decoded)
            user_filename = os.path.basename(hea_path) + ' / ' + os.path.basename(dat_path)
            return render_template('result.html',
                top3=top3, preds=decoded, filename=user_filename,
                freq_name=freq_name, name='', age=age, sex=sex, patient_id=patient_id, notes=notes,
                ai_report=ai_report
            )
        except Exception as e:
            flash(f"Prediction error: {str(e)}")
            return redirect(url_for('index'))
    # Else: fallback to manual upload fields as before
    hea_100 = request.files.get('hea_100')
    dat_100 = request.files.get('dat_100')
    hea_500 = request.files.get('hea_500')
    dat_500 = request.files.get('dat_500')
    record_file = None
    freq_name = None

    # Helper: check present, named & non-empty
    def file_valid(f):
        return f and f.filename and f.filename.strip() and f.stream and f.filename != 'None' and len(f.read()) > 0
    # After read(), must seek(0) before use
    if hea_100: hea_100.seek(0)
    if dat_100: dat_100.seek(0)
    if hea_500: hea_500.seek(0)
    if dat_500: dat_500.seek(0)

    # Use the first valid upload present (100Hz then 500Hz)
    match100 = file_valid(hea_100) and file_valid(dat_100)
    if match100:
        base_hea = os.path.splitext(os.path.basename(hea_100.filename))[0]
        base_dat = os.path.splitext(os.path.basename(dat_100.filename))[0]
        if base_hea != base_dat:
            flash(f"100 Hz file base names do not match: '{hea_100.filename}' and '{dat_100.filename}'")
            return redirect(request.url)
        freq_name = '100 Hz'
        record_file = (hea_100, dat_100)
    else:
        match500 = file_valid(hea_500) and file_valid(dat_500)
        if match500:
            base_hea = os.path.splitext(os.path.basename(hea_500.filename))[0]
            base_dat = os.path.splitext(os.path.basename(dat_500.filename))[0]
            if base_hea != base_dat:
                flash(f"500 Hz file base names do not match: '{hea_500.filename}' and '{dat_500.filename}'")
                return redirect(request.url)
            freq_name = '500 Hz'
            record_file = (hea_500, dat_500)
        else:
            msg = []
            if not (file_valid(hea_100) or file_valid(dat_100)) and not (file_valid(hea_500) or file_valid(dat_500)):
                msg.append('You must upload a .hea and .dat file for either 100 Hz or 500 Hz!')
            if hea_100 and not file_valid(hea_100):
                msg.append(f"'100 Hz .hea' file is missing or empty: '{hea_100.filename}'")
            if dat_100 and not file_valid(dat_100):
                msg.append(f"'100 Hz .dat' file is missing or empty: '{dat_100.filename}'")
            if hea_500 and not file_valid(hea_500):
                msg.append(f"'500 Hz .hea' file is missing or empty: '{hea_500.filename}'")
            if dat_500 and not file_valid(dat_500):
                msg.append(f"'500 Hz .dat' file is missing or empty: '{dat_500.filename}'")
            flash("; ".join(msg) or "Missing required files.")
            return redirect(request.url)

    # Reset file pointer after check
    record_file[0].seek(0)
    record_file[1].seek(0)
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        base = os.path.join(tmpdir, 'record')
        hea_path = base + '.hea'
        dat_path = base + '.dat'
        record_file[0].save(hea_path)
        record_file[1].save(dat_path)
        import wfdb
        try:
            signal, meta = wfdb.rdsamp(base)
            age = str(meta.get('age', '')) if 'age' in meta else ''
            sex = str(meta.get('sex', '')) if 'sex' in meta else ''
            patient_id = meta.get('record_name', '')
        except Exception as e:
            flash(f"Error reading WFDB files: {e}")
            return redirect(url_for('index'))
        arr = signal.T
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model, class_names, input_length = load_model(model_path, device)
        try:
            arr = preprocess_signal(arr, input_length)
            preds = predict_ecg(model, arr, device)
            decoded = [(cls, diagnosis_map.get(cls, cls), float(score)) for cls, score in zip(class_names, preds)]
            top3 = sorted(decoded, key=lambda x: -x[2])[:3]
            ai_report = summarize_with_gemini(top3, decoded)
            user_filename = (record_file[0].filename or '') + ' / ' + (record_file[1].filename or '')
            return render_template('result.html',
                top3=top3, preds=decoded, filename=user_filename,
                freq_name=freq_name, name='', age=age, sex=sex, patient_id=patient_id, notes=notes,
                ai_report=ai_report
            )
        except Exception as e:
            flash(f"Prediction error: {str(e)}")
            return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)
