import time
import cv2
import mediapipe as mp


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

#(fingertip, PIP joint) landmark indices for index, middle, ring and pinky
FINGER = [(8, 6), (12, 10), (16, 14), (20, 18)]

#No Curled Finger Ratio
EXTENDED_RATIO = 1.15

#Round timing
COUNTDOWN_SECONDS = 3   #seconds of countdown before the gestures are locked in
RESULT_SECONDS = 3      #seconds the result stays on screen

#Colours (OpenCV uses BGR order: Blue, Green, Red - not RGB!)
PLAYER1_COLOR = (255, 200, 0)    #light blue
PLAYER2_COLOR = (0, 165, 255)    #orange
WHITE = (255, 255, 255)
YELLOW = (0, 255, 255)
GREEN = (0, 220, 0)
RED = (60, 60, 255)

FONT = cv2.FONT_HERSHEY_SIMPLEX

#Draw text with a black outline so it is readable on any background
def draw_text(frame, text, position, color, scale=0.8, thickness=2):
    cv2.putText(frame, text, position, FONT, scale, (0, 0, 0), thickness + 4, cv2.LINE_AA)
    cv2.putText(frame, text, position, FONT, scale, color, thickness, cv2.LINE_AA)

#Same as draw_text, but centred horizontally on the frame (optionally on a dark panel)
def draw_centered_text(frame, text, y, color, scale=1.0, thickness=2, panel=False):
    (text_width, text_height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    x = (frame.shape[1] - text_width) // 2
    if panel:
        draw_panel(frame, (x - 15, y - text_height - 15), (x + text_width + 15, y + baseline + 15))
    draw_text(frame, text, (x, y), color, scale, thickness)

#Draw a semi-transparent dark rectangle behind text
def draw_panel(frame, top_left, bottom_right, alpha=0.6):
    overlay = frame.copy()
    cv2.rectangle(overlay, top_left, bottom_right, (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

#Distance between two points
def distance(point1, point2):
    return ((point1.x -point2.x) ** 2 + (point1.y - point2.y)  ** 2) ** 0.5

#Check if a finger is extended or not using the distance between the tip and Pip of the finger
#compared to the distance between the Pip and wrist
def is_finger_extended(handlandmarks):
    lm = handlandmarks.landmark
    wrist = lm[0]
    return [distance(lm[tip], wrist) > distance(lm[pip], wrist) * EXTENDED_RATIO for tip, pip in FINGER]

#determine the hand gesture based on the status of each finger
def hand_status(hand_landmarks):
    index, middle, ring, pinky = is_finger_extended(hand_landmarks)
    if not any([index, middle, ring, pinky]):
        return "Rock"
    if all([index, middle, ring, pinky]):
        return "Paper"
    if index and middle and not ring and not pinky:
        return "Scissors"
    return "Unknown"

#Determine the game status based on the hand gestures of both players
def game_status(hand1, hand2):
    if hand1 == "Unknown" or hand2 == "Unknown":
        return "Game cannot be played"
    if hand1 == hand2:
        return "Draw"
    elif (hand1 == "Rock" and hand2 == "Scissors") or   (hand1 == "Scissors" and hand2 == "Paper") or (hand1 == "Paper" and hand2 == "Rock"):
        return "Player 1 Wins"
    else:
        return "Player 2 Wins"


def assign_players(multi_hand_landmarks):
    if not multi_hand_landmarks:
        return []
    hands = sorted(multi_hand_landmarks, key=lambda h: h.landmark[0].x ) #0 = wrist landmark

    if len(hands) == 2:
        return [(1, hands[0]), (2, hands[1])]
    if len(hands) == 1:
        return [(1 if hands[0].landmark[0].x < 0.5 else 2, hands[0])]
    return[]


def run_hand_tracking():
    #Opening Video Capture
    cam = cv2.VideoCapture(1)

    if not cam.isOpened():
        print("Error: Phone couldnt broadcast video")
        cam.release()
        return

    with mp_hands.Hands(
        model_complexity=1,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        #Round state: "WAITING" -> "COUNTDOWN" -> "RESULT" -> back to "WAITING"
        state = "WAITING"
        state_start = 0
        score1 = 0
        score2 = 0
        locked1 = ""
        locked2 = ""
        round_result = ""

        while cam.isOpened():
            success, frame = cam.read()
            if not success:
                print("Empty Frame")
                break

            hand1 = "Unknown"
            hand2 = "Unknown"

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            detected_hands = results.multi_hand_landmarks or []

            players = assign_players(detected_hands)
            for player_num, hand_landmarks in players:
                color = PLAYER1_COLOR if player_num == 1 else PLAYER2_COLOR
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=hand_landmarks,
                    connections=mp_hands.HAND_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing.DrawingSpec(color=color, thickness=3, circle_radius=4),
                    connection_drawing_spec=mp_drawing.DrawingSpec(color=color, thickness=2),
                )

                if player_num == 1:
                    hand1 = hand_status(hand_landmarks)
                else:
                    hand2 = hand_status(hand_landmarks)

            #Time spent in the current state
            elapsed = time.time() - state_start

            if state == "COUNTDOWN" and elapsed >= COUNTDOWN_SECONDS:
                #Lock in the gestures at this moment and decide the round
                locked1 = hand1
                locked2 = hand2
                round_result = game_status(locked1, locked2)
                if round_result == "Player 1 Wins":
                    score1 += 1
                elif round_result == "Player 2 Wins":
                    score2 += 1
                state = "RESULT"
                state_start = time.time()

            elif state == "RESULT" and elapsed >= RESULT_SECONDS:
                state = "WAITING"

            #The message and its colour depend on the state
            if state == "WAITING":
                message = "Press SPACE to start a round"
                message_color = WHITE
            elif state == "COUNTDOWN":
                message = "Get ready!"
                message_color = YELLOW
            else:
                message = f"{locked1} vs {locked2}: {round_result}"
                if "Wins" in round_result:
                    message_color = GREEN
                elif round_result == "Draw":
                    message_color = YELLOW
                else:
                    message_color = RED

            #Thin line down the middle showing the two player zones
            cv2.line(frame, (width // 2, 0), (width // 2, height), (150, 150, 150), 1)

            #Dark panel behind the text so it stays readable on any background
            draw_panel(frame, (10, 10), (330, 145))
            draw_text(frame, f"Player 1: {hand1}", (20, 45), PLAYER1_COLOR)
            draw_text(frame, f"Player 2: {hand2}", (20, 85), PLAYER2_COLOR)
            draw_text(frame, f"Score  {score1} - {score2}", (20, 125), WHITE)

            #Big countdown number in the middle, message at the bottom
            if state == "COUNTDOWN":
                draw_centered_text(frame, str(COUNTDOWN_SECONDS - int(elapsed)), height // 2, YELLOW, 6, 10)
            draw_centered_text(frame, message, height - 40, message_color, 1.0, 2, panel=True)

            #This finally displays the frame with the hand tracking and game status
            cv2.imshow("Hand Tracking , Now ROCK PAPER SCISSORS", frame)

            #Read the keyboard once per frame
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord(' ') and state == "WAITING":
                state = "COUNTDOWN"
                state_start = time.time()

    #Closing the video capture and destroying all windows
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_hand_tracking()
