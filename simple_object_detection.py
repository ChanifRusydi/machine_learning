from ultralytics import YOLO
import cv2
import time
import random
import argparse

# set the camera video capture
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # set the width resolution
cap.set(4, 480)  # set the height resolution

model = YOLO("best_yolov8.pt")


# object classes that we use
classNames =['person','bicycle','car','motorcycle','bus','train','truck','traffic light','fire hydrant','stop sign','cat','dog']

while True:
    start_time = time.time()
    success, image = cap.read() # read the camera frame
    result = model.predict(image, stream=True ) # detect the object
    stop_time = time.time()

    delta_time = stop_time - start_time 
    fps = 1/delta_time # calculate the fps
    start_time = stop_time
    cv2.putText(image, str(fps), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2) # put the fps on the image
    cv2.imshow("Detect", image) # show the image
    if cv2.waitKey(1) & 0xFF == ord('q'): # if press q, then stop the program
        break

# def detect(image, stream):
#     results = model.predict(image, stream=stream)
#     result = results[0]
#     status = 0
#     box = []

#     if len(result.boxes) > 0:
#         for i in range(len(result.boxes)):
#             box.append(result.boxes[i])
#             color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
#             class_id, xyxy, conf, xywh = box[i].cls.item() , box[i].xyxy.tolist(), box[i].conf.item(), box[i].xywh.tolist()
#             # coordinates, class_id, conf = box[i].xyxy[0].tolist(), box[i].cls[0].item(), box[i].conf[0].item()
#             x1, y1, x2, y2 = int(xyxy[0][0]), int(xyxy[0][1]), int(xyxy[0][2]), int(xyxy[0][3])
#             class_name = result.names[class_id]
#             image = cv2.rectangle(image, (x1, y1), (x2, y2),color=color, thickness=2)
#             image = cv2.putText(image, class_name, (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 1, color=color, thickness=2)
#             status = 1
#     else:
#         status = -1
#     return status, image
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--model", type=str, default="exp100.pt", help="model choice, please check the model available in this directory")
#     parser.add_argument("--stream", type=bool, default=False, help="if False, inference results will accumulate in RAM unless `stream=True`, https://github.com/ultralytics/ultralytics/blob/main/ultralytics/engine/predictor.py")
#     args = parser.parse_args()
#     # load the model
#     model = YOLO(args.model)

#     start_time = 0
    
#     while True:
#         success, image = cap.read() # read the camera frame
#         status, image = detect(image, args.stream) # detect the object
#         stop_time = time.time() 
#         delta_time = stop_time - start_time 
#         fps = 1/delta_time # calculate the fps
#         start_time = stop_time
#         cv2.putText(image, str(fps), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2) # put the fps on the image
#         cv2.imshow("Detect", image) # show the image
#         if cv2.waitKey(1) & 0xFF == ord('q'): # if press q, then stop the program
#             break

# cap.release()
# cv2.destroyAllWindows()