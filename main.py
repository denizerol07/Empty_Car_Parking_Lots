import cv2
import pickle

img = cv2.imread("park2.jpg")
positions = []

rect_w, rect_h = 107, 48

def mouseClick(event, x, y, flags, params):
    if event == cv2.EVENT_LBUTTONDOWN:
        positions.append((x, y))
        print("Added:", (x, y))

    if event == cv2.EVENT_RBUTTONDOWN:
        for i, pos in enumerate(positions):
            px, py = pos
            if px <= x <= px + rect_w and py <= y <= py + rect_h:
                positions.pop(i)
                print("Removed:", pos)
                break

    with open("data/source/CarParkPos2", "wb") as f:
        pickle.dump(positions, f)

cv2.imshow("Select", img)
cv2.setMouseCallback("Select", mouseClick)
cv2.waitKey(0)
cv2.destroyAllWindows()
