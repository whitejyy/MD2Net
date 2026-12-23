from ultralytics import YOLO

model = YOLO('/root/yolov13/runs/detect/train/weights/best.pt')

# Evaluate model performance on the validation set
metrics = model.val(data='/root/yolov13/datasets/data.yaml')
