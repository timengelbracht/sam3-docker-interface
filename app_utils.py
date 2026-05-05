from __future__ import annotations

import os
import shutil
import zipfile
from typing import Any
from typing import Callable

import numpy as np
from flask import Flask, jsonify, send_file

app = Flask(__name__)
TMP_PATH = "/home/"

def _prepare_function_call(request):
    # 1. Handle the files (image.npy)
    files = request.files
    
    # 2. Handle the URL parameters (?prompts=door&prompts=handle...)
    args = request.args
    kwargs = {}
    
    for key in args.keys():
        values = args.getlist(key)
        if len(values) > 1:
            # For multiple values (prompts), convert each and keep as a list
            kwargs[key] = [_convert(v) for v in values]
        else:
            # For single values, convert the first item
            kwargs[key] = _convert(values[0])
            
    return files, kwargs

def _convert(val):
    # Ensure this function only takes ONE argument
    try:
        if val.lower() == 'true': return True
        if val.lower() == 'false': return False
        if '.' in val: return float(val)
        return int(val)
    except (ValueError, AttributeError):
        return val


def _save_files(file_dict: dict[str, (Callable, np.ndarray)],
                start_path: (str | bytes)) -> str:
    tmp_path = os.path.join(str(start_path), "tmp")
    if os.path.exists(tmp_path):
        shutil.rmtree(tmp_path)
    os.makedirs(tmp_path, exist_ok=False)

    for name, (save_func, content) in file_dict.items():
        file_path = os.path.join(str(tmp_path), name)
        save_func(file_path, content)

    zip_path = os.path.join(tmp_path, "zip.zip")
    files = [f for f in os.listdir(tmp_path) if
             os.path.isfile(os.path.join(tmp_path, f))]
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for file in files:
            filepath = os.path.join(tmp_path, file)
            zipf.write(filepath, file)

    return zip_path


def handle_return(output_dict: dict[str, Any]):
    status_code = output_dict["status_code"]
    if status_code == 200:
        file_dict = output_dict["file_dict"]
        zip_path = _save_files(file_dict, TMP_PATH)
        return send_file(zip_path, as_attachment=True)
    else:
        message = output_dict["message"]
        return jsonify({"error": message}), status_code

