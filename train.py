from ultralytics import YOLO

model = YOLO('/root/yolov13/ultralytics/cfg/models/v13/yolov13n.yaml')
# Train the model
results = model.train(
  data='/root/yolov13/datasets/data.yaml',
  epochs=200, 
  batch=16, 
  imgsz=640
)

