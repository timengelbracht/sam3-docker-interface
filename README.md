# SAM3 Deployment and Client Implementation

## Docker Setup

docker build -t sam3-robot:latest .

docker run -p 5004:5004 --gpus all \
  -e HF_TOKEN=<your_token> \
  -v /home/cvg-robotics/tim_ws/reachy2-stack/.hf_cache/hub:/home/.cache/huggingface/hub \
  sam3-robot:latest

---

## Call Stack Example (Client Side)

Spot api

    depth_response, color_response = get_camera_rgbd(
        in_frame="image",
        vis_block=False,
        cut_to_size=False,
    )
    stow_arm()
    predictions = predict_sam3drawer(
        color_response[0], config, input_format="bgr", vis_block=True
    )

---

## Predict Drawer Implementation

def predict_sam3drawer(
    image: np.ndarray,
    config: Config,
    logger: Optional[Logger] = None,
    timeout: int = 90,
    input_format: str = "rgb",
    vis_block: bool = False,
) -> list[Detection] | None:
    assert image.shape[-1] == 3
    if input_format == "bgr":
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    address_details = config["servers"]["sam3drawer"]
    address = f"http://{address_details['ip']}:{address_details['port']}/{address_details['route']}"
    tmp_path = prep_tmp_path(config)

    # NEW: Get all labels from CATEGORIES to use as prompts
    # Result: ["door", "handle", "cabinet door", "refrigerator door"]
    prompts = [CATEGORIES_ARTIGS[str(i)] for i in range(len(CATEGORIES_ARTIGS))]

    save_data = [("image.npy", np.save, image)]
    image_path, *_ = save_files(save_data, tmp_path)

    paths_dict = {"image": image_path}
    
    # NEW: Pass the list of prompts to the server
    kwargs = {"prompts": prompts, "score_threshold": 0.2}

    if logger:
        logger.info(f"Sending request to {address} with prompts: {prompts}")
    
    # Note: send_request is located in the docker_communication.py file in this folder
    contents = send_request(address, paths_dict, kwargs, timeout, tmp_path)

    if len(contents.get("bboxes", [])) == 0:
        if vis_block: draw_boxes(image, [])
        return []

    bboxes = contents["bboxes"]
    scores = contents["scores"]
    # NEW: The server should now return which prompt index matched each box
    class_ids = contents["labels"] 

    detections = []
    for bbox, score, cls_id in zip(bboxes, scores, class_ids):
        name = CATEGORIES_ARTIGS[str(int(cls_id))]
        if score < 0.2:
            continue
        det = Detection(
            name=name,
            conf=float(score),
            bbox=BBox(*bbox)
        )
        detections.append(det)

    if vis_block:
        draw_boxes(image, detections)

    return detections

---

## Docker Communication

The logic for handling the API requests and zip-file parsing is contained in the d
