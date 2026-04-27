import cv2
import cv2.face
import pyttsx3
from scipy.spatial import distance
import numpy as np

# INITIALIZING THE pyttsx3 SO THAT 
# ALERT AUDIO MESSAGE CAN BE DELIVERED
engine = pyttsx3.init()

# SETTING UP OF CAMERA TO 1 YOU CAN
# EVEN CHOOSE 0 IN PLACE OF 1
cap = cv2.VideoCapture(0)

# FACE DETECTION OR MAPPING THE FACE TO
# GET THE Eye AND EYES DETECTED
face_detector = cv2.CascadeClassifier('haarcascade_frontalface_alt2.xml')

# PUT THE LOCATION OF .DAT FILE (FILE FOR
# PREDECTING THE LANDMARKS ON FACE )
facemark = cv2.face.createFacemarkLBF()
facemark.loadModel('lbfmodel.yaml')

# FUNCTION CALCULATING THE ASPECT RATIO FOR
# THE Eye BY USING EUCLIDEAN DISTANCE FUNCTION
def Detect_Eye(eye):
    poi_A = distance.euclidean(eye[1], eye[5])
    poi_B = distance.euclidean(eye[2], eye[4])
    poi_C = distance.euclidean(eye[0], eye[3])
    aspect_ratio_Eye = (poi_A+poi_B)/(2*poi_C)
    return aspect_ratio_Eye


# MAIN LOOP IT WILL RUN ALL THE UNLESS AND 
# UNTIL THE PROGRAM IS BEING KILLED BY THE USER
while True:
    null, frame = cap.read()
    if not null or frame is None:
        print('Failed to capture frame')
        break
    frame = cv2.resize(frame, (frame.shape[1] // 3 * 3, frame.shape[0] // 3 * 3))
    gray_scale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(gray_scale)
    faces = np.array(faces)

    landmarks = []
    success = facemark.fit(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), faces, landmarks)

    if success:
        for i, face_rect in enumerate(faces):
            landmark = landmarks[i]
            leftEye = [(int(landmark[n].x), int(landmark[n].y)) for n in range(42, 48)]
            rightEye = [(int(landmark[n].x), int(landmark[n].y)) for n in range(36, 42)]

            # Draw eye contours
            for n in range(42, 48):
                x = int(landmark[n].x)
                y = int(landmark[n].y)
                next_point = n + 1 if n < 47 else 42
                x2 = int(landmark[next_point].x)
                y2 = int(landmark[next_point].y)
                cv2.line(frame, (x, y), (x2, y2), (0, 255, 0), 1)

            for n in range(36, 42):
                x = int(landmark[n].x)
                y = int(landmark[n].y)
                next_point = n + 1 if n < 41 else 36
                x2 = int(landmark[next_point].x)
                y2 = int(landmark[next_point].y)
                cv2.line(frame, (x, y), (x2, y2), (255, 255, 0), 1)

            # CALCULATING THE ASPECT RATIO FOR LEFT 
            # AND RIGHT EYE
            right_Eye = Detect_Eye(rightEye)
            left_Eye = Detect_Eye(leftEye)
            Eye_Rat = (left_Eye + right_Eye) / 2

            # NOW ROUND OF THE VALUE OF AVERAGE MEAN 
            # OF RIGHT AND LEFT EYES
            Eye_Rat = round(Eye_Rat, 2)

            # THIS VALUE OF 0.25 (YOU CAN EVEN CHANGE IT) 
            # WILL DECIDE WHETHER THE PERSONS'S EYES ARE CLOSE OR NOT
            if Eye_Rat < 0.25:
                cv2.putText(frame, 'DROWSINESS DETECTED', (50, 100),
                            cv2.FONT_HERSHEY_PLAIN, 2, (21, 56, 210), 3)
                cv2.putText(frame, 'Alert!!!! WAKE UP DUDE', (50, 450),
                            cv2.FONT_HERSHEY_PLAIN, 2, (21, 56, 212), 3)

                # CALLING THE AUDIO FUNCTION OF TEXT TO 
                # AUDIO FOR ALERTING THE PERSON
                engine.say('Alert!!!! WAKE UP DUDE')
                engine.runAndWait()

    cv2.imshow('Drowsiness DETECTOR IN OPENCV2', frame)
    key = cv2.waitKey(9)
    if key == 20:
        break
cap.release()
cv2.destroyAllWindows()
