
import cv2
import mediapipe as mp
import numpy as np

# ==============================
# CONFIGURATION
# ==============================

WIDTH = 1280
HEIGHT = 720

BRUSH_THICKNESS = 8
ERASER_THICKNESS = 60

# Colors in BGR
COLORS = {
    "BLUE": (255, 0, 0),
    "GREEN": (0, 255, 0),
    "RED": (0, 0, 255),
    "YELLOW": (0, 255, 255),
    "WHITE": (255, 255, 255),
    "PURPLE": (255, 0, 255)
}

current_color = COLORS["BLUE"]
current_thickness = BRUSH_THICKNESS

# ==============================
# MEDIAPIPE SETUP
# ==============================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ==============================
# CAMERA SETUP
# ==============================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

prev_x, prev_y = 0, 0

# ==============================
# HELPER FUNCTIONS
# ==============================

def fingers_up(hand_landmarks):
    landmarks = hand_landmarks.landmark

    index_up = landmarks[8].y < landmarks[6].y
    middle_up = landmarks[12].y < landmarks[10].y
    ring_up = landmarks[16].y < landmarks[14].y
    pinky_up = landmarks[20].y < landmarks[18].y

    return index_up, middle_up, ring_up, pinky_up


def draw_toolbar(frame):

    cv2.rectangle(frame, (0, 0), (WIDTH, 90), (35, 35, 35), -1)

    buttons = [
        ("BLUE", COLORS["BLUE"]),
        ("GREEN", COLORS["GREEN"]),
        ("RED", COLORS["RED"]),
        ("YELLOW", COLORS["YELLOW"]),
        ("PURPLE", COLORS["PURPLE"])
    ]

    x = 15

    for name, color in buttons:

        cv2.rectangle(
            frame,
            (x, 15),
            (x + 100, 65),
            color,
            -1
        )

        cv2.putText(
            frame,
            name,
            (x + 10, 47),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )

        x += 115

    cv2.putText(
        frame,
        "ERASER",
        (590, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "CLEAR: C",
        (730, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "SAVE: S",
        (880, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


# ==============================
# MAIN LOOP
# ==============================

try:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Camera frame not available.")
            break

        frame = cv2.flip(frame, 1)

        frame = cv2.resize(frame, (WIDTH, HEIGHT))

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb_frame)

        draw_toolbar(frame)

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                landmarks = hand_landmarks.landmark

                index_up, middle_up, ring_up, pinky_up = (
                    fingers_up(hand_landmarks)
                )

                # Index finger coordinates
                x = int(landmarks[8].x * WIDTH)
                y = int(landmarks[8].y * HEIGHT)

                # Middle finger coordinates
                mx = int(landmarks[12].x * WIDTH)
                my = int(landmarks[12].y * HEIGHT)

                # Both index and middle fingers up:
                # Selection mode
                if index_up and middle_up:

                    prev_x, prev_y = 0, 0

                    if y < 90:

                        if x < 115:
                            current_color = COLORS["BLUE"]
                            current_thickness = BRUSH_THICKNESS

                        elif x < 230:
                            current_color = COLORS["GREEN"]
                            current_thickness = BRUSH_THICKNESS

                        elif x < 345:
                            current_color = COLORS["RED"]
                            current_thickness = BRUSH_THICKNESS

                        elif x < 460:
                            current_color = COLORS["YELLOW"]
                            current_thickness = BRUSH_THICKNESS

                        elif x < 575:
                            current_color = COLORS["PURPLE"]
                            current_thickness = BRUSH_THICKNESS

                        elif x < 700:
                            current_thickness = ERASER_THICKNESS

                # Only index finger up:
                # Drawing mode
                elif index_up and not middle_up:

                    cv2.circle(
                        frame,
                        (x, y),
                        10,
                        current_color,
                        -1
                    )

                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = x, y

                    cv2.line(
                        canvas,
                        (prev_x, prev_y),
                        (x, y),
                        current_color,
                        current_thickness
                    )

                    prev_x, prev_y = x, y

                else:
                    prev_x, prev_y = 0, 0

        else:
            prev_x, prev_y = 0, 0

        # Combine canvas with webcam
        gray_canvas = cv2.cvtColor(
            canvas,
            cv2.COLOR_BGR2GRAY
        )

        _, mask = cv2.threshold(
            gray_canvas,
            10,
            255,
            cv2.THRESH_BINARY
        )

        mask_inv = cv2.bitwise_not(mask)

        frame_bg = cv2.bitwise_and(
            frame,
            frame,
            mask=mask_inv
        )

        canvas_fg = cv2.bitwise_and(
            canvas,
            canvas,
            mask=mask
        )

        output = cv2.add(
            frame_bg,
            canvas_fg
        )

        # Status
        cv2.putText(
            output,
            "AIR CANVAS",
            (WIDTH - 230, HEIGHT - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Virtual Air Canvas",
            output
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("c"):
            canvas[:] = 0

        elif key == ord("s"):
            cv2.imwrite("my_drawing.png", canvas)
            print("Drawing saved: my_drawing.png")

        elif key == ord("q"):
            break

finally:

    cap.release()
    hands.close()
    cv2.destroyAllWindows()
