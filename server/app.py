import io
import os
import sys
import uuid
import threading
import zipfile
import subprocess
from pathlib import Path
from datetime import datetime

from flask import Flask, request, jsonify
from flask_cors import CORS


WORKSPACE = Path(__file__).resolve().parents[1]
DATA_DIR = WORKSPACE / 'data'
UPLOADS_DIR = WORKSPACE / 'uploads'
VIEWER_VOLUME_DIR = WORKSPACE / 'viewer' / 'public' / 'volume'
OUT_DIR = WORKSPACE / 'out'


app = Flask(
    __name__,
    static_folder=str(WORKSPACE / 'viewer'),
    static_url_path=''
)
CORS(app)


jobs = {}  # job_id -> {status: queued|running|done|error, message: str}
jobs_lock = threading.Lock()


def set_job(job_id, status, message=''):
    with jobs_lock:
        jobs[job_id] = {'status': status, 'message': message}


def extract_zip_to_dir(zip_bytes: bytes, dest_dir: Path):
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        zf.extractall(dest_dir)


def run_cmd(cmd, cwd: Path):
    proc = subprocess.run(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc.returncode, proc.stdout


def worker(job_id: str, dataset_dir: Path, iters: int = 400):
    try:
        set_job(job_id, 'running', 'Training started')

        # Minimal training
        train_cmd = [
            sys.executable, '-m', 'src.train',
            '--dataset', 'blender',
            '--data', str(dataset_dir),
            '--iters', str(iters),
            '--batch-rays', '1024',
            '--n-samples', '48',
            '--n-samples-fine', '0'
        ]
        code, out = run_cmd(train_cmd, WORKSPACE)
        if code != 0:
            set_job(job_id, 'error', f'Training failed (code {code})')
            return

        # Export to the viewer volume folder
        ckpt = OUT_DIR / 'ckpt.pt'
        export_cmd = [
            sys.executable, '-m', 'src.export_volume',
            '--ckpt', str(ckpt),
            '--res', '64',
            '--out', str(VIEWER_VOLUME_DIR)
        ]
        code, out = run_cmd(export_cmd, WORKSPACE)
        if code != 0:
            set_job(job_id, 'error', f'Export failed (code {code})')
            return

        set_job(job_id, 'done', 'Training and export complete')
    except Exception as e:
        set_job(job_id, 'error', f'Exception: {e}')


@app.route('/')
def index():
    # Serve the viewer index.html
    return app.send_static_file('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    file = request.files.get('file')
    if not file:
        return jsonify({'error': 'No file provided. Upload a ZIP containing images/ and transforms_train.json'}), 400

    # Prepare dirs
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    job_id = uuid.uuid4().hex[:8]
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    job_dir = DATA_DIR / f'upload_{ts}_{job_id}'
    job_dir.mkdir(parents=True, exist_ok=True)

    # Save and extract
    zip_bytes = file.read()
    try:
        extract_zip_to_dir(zip_bytes, job_dir)
    except zipfile.BadZipFile:
        return jsonify({'error': 'Invalid ZIP file'}), 400

    # Basic validation
    transforms = job_dir / 'transforms_train.json'
    images_dir = job_dir / 'images'
    if not transforms.exists() or not images_dir.exists():
        return jsonify({'error': 'ZIP must contain images/ directory and transforms_train.json at root'}), 400

    set_job(job_id, 'queued', 'Job queued')

    # Start background training/export
    # Optional iterations override
    try:
        iters = int(request.form.get('iters', '400'))
    except ValueError:
        iters = 400
    th = threading.Thread(target=worker, args=(job_id, job_dir, iters), daemon=True)
    th.start()

    return jsonify({'jobId': job_id, 'status': 'queued'})


@app.route('/status/<job_id>')
def status(job_id):
    with jobs_lock:
        info = jobs.get(job_id)
    if not info:
        return jsonify({'error': 'Unknown job'}), 404
    return jsonify({'jobId': job_id, **info})


def main():
    port = int(os.environ.get('PORT', '8001'))
    app.run(host='0.0.0.0', port=port, debug=False)


if __name__ == '__main__':
    main()
