import os
import sys
from flask import Flask, request
from app_utils import _prepare_function_call, handle_return

# Add sam3 to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'sam3')))
from sam3_interface import predict

app = Flask(__name__)

@app.route("/sam3drawer/predict", methods=["POST"])
def sam3_predict():
    print("test")
    # _prepare_function_call handles files and URL params (like ?prompt=drawer)
    files, kwargs = _prepare_function_call(request)
    
    # Run SAM 3 logic
    output_dict = predict(files, **kwargs)
    
    return handle_return(output_dict)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5004, debug=True)
