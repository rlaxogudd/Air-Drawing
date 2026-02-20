import cv2
import numpy as np
import os 
import HandTrackingModule as htm

######################
brushThickness = 10
#########################

folderPath = "header"
myList = os.listdir(folderPath)
overlayList = []

for imPath in myList:
    image = cv2.imread(f'{folderPath}/{imPath}')
    overlayList.append(image)

header = overlayList[0]
drawColor = (13, 13, 207)

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

detector = htm.handDetector(detectionCon=0.85)
xp, yp = 0, 0
imgCanvas = np.zeros((720, 1280, 3), np.uint8)

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    img = detector.findHands(img)
    lmlist, bbox = detector.findPosition(img, draw=False)

    if len(lmlist) != 0:

        x1, y1 = lmlist[8][1:]
        x2, y2 = lmlist[12][1:]

        fingers = detector.fingersUp()

        # ---------------- TAM SİLME MODU (TÜM PARMAKLAR AÇIK) ----------------
        if all(fingers[1:]):

            xp, yp = 0, 0   # çizim tamamen durur

            xList = [lm[1] for lm in lmlist]
            yList = [lm[2] for lm in lmlist]

            xmin, xmax = min(xList), max(xList)
            ymin, ymax = min(yList), max(yList)

            xmin, ymin = max(0, xmin), max(0, ymin)
            xmax, ymax = min(1280, xmax), min(720, ymax)

            imgCanvas[ymin:ymax, xmin:xmax] = 0
            cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (255, 255, 255), 2)

        # ---------------- SEÇİM MODU ----------------
        elif fingers[1] and fingers[2] and not fingers[3]:


            xp, yp = 0, 0
            cv2.rectangle(img, (x1, y1-10), (x2, y2+10), drawColor, cv2.FILLED)

            if y1 < 117:
                if 150 < x1 < 350:
                    header = overlayList[0]
                    drawColor = (13, 13, 207)
                elif 450 < x1 < 650:
                    header = overlayList[1]
                    drawColor = (189, 128, 15)
                elif 700 < x1 < 850:
                    header = overlayList[2]
                    drawColor = (0, 155, 12)
                elif 950 < x1 < 1100:
                    header = overlayList[3]
                    drawColor = (0, 0, 0)

        # ---------------- ÇİZİM MODU (SADECE INDEX) ----------------
        elif fingers[1] and not fingers[2]:


            cv2.circle(img, (x1, y1), 10, drawColor, cv2.FILLED)

            if xp == 0 and yp == 0:
                xp, yp = x1, y1

            cv2.line(img, (xp, yp), (x1, y1), drawColor, brushThickness)
            cv2.line(imgCanvas, (xp, yp), (x1, y1), drawColor, brushThickness)

            xp, yp = x1, y1

        else:
            xp, yp = 0, 0

    # ---------------- CANVAS BİRLEŞTİRME ----------------
    imgGray = cv2.cvtColor(imgCanvas, cv2.COLOR_BGR2GRAY)
    _, imgInv = cv2.threshold(imgGray, 50, 255, cv2.THRESH_BINARY_INV)
    imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)

    img = cv2.bitwise_and(img, imgInv)
    img = cv2.bitwise_or(img, imgCanvas)

    img[0:117, 0:1280] = header

    cv2.imshow("Image", img)
    cv2.imshow("Canvas", imgCanvas)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
