import cv2
import mediapipe as mp
import time
from collections import deque

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

#fist edge and tip coordinates for each finger
FINGER = [(8, 6), (12, 10), (16, 14), (20, 18)]

#No Curled Finger Ratio
EXTENDED_RATIO = 1.15

#Round timing
COUNT_DOWN = 3
RESULT_DISPLAY_TIME = 3
READY_HOLD_TIME = 1.0 

#Gesture Stabilisation Via Frames
GESTURE_WINDOW = 5
MIN_GESTURE_VOTES = 4

#Colors
P1_COLOUR = (255, 170, 60)    # blue
P2_COLOUR = (60, 120, 255)    # orange
YELLOW = (0, 220, 255)        # waiting / countdown
GREEN = (0, 220, 0)           # result
RED = (0, 0, 255)             # round couldn't be played

#Distance between two points
def distance(point1, point2):
    return ((point1.x -point2.x) ** 2 + (point1.y - point2.y)  ** 2) ** 0.5

#Check if a finger is extended or not using the distance between the tip and Pip of the finger
#compared to the distance between the Pip and wrist
def is_finger_extended(handlandmarks):
    lm = handlandmarks.landmark
    wrist = lm[0]
    return [distance(lm[tip], wrist) > distance(lm[pip], wrist) * EXTENDED_RATIO for tip, pip in FINGER]

def is_ready_gesture(hand_landmarks):
    fingers = is_finger_extended(hand_landmarks)
    return all(fingers)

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

#Stabilize the detected gestures over a window of frames to reduce noise and misdetections
def stabilize_gesture(history, new_gesture):
    history.append(new_gesture)
    
    for gesture in ["Rock", "Paper", "Scissors"]:
        if history.count(gesture) >= MIN_GESTURE_VOTES:
            return gesture  
        
    return "Unknown"  # If no gesture has enough votes, return "Unknown"    
            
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

def score_panel_background(frame):
    panel_width = min(520, frame.shape[1])
    panel_height = min(145, frame.shape[0])
    
    roi = frame[0:panel_height, 0:panel_width]
    overlay = roi.copy()
    
    cv2.rectangle(overlay, (0, 0), (panel_width, panel_height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, roi, 0.45, 0, roi)


def run_hand_tracking():
    #Opening Video Capture
    cam = cv2.VideoCapture(1)
    
    p1_gesture_history = deque(maxlen=GESTURE_WINDOW)
    p2_gesture_history = deque(maxlen=GESTURE_WINDOW)
    
    #My Round's state
    game_state = "WAITING"
    countdown_start_time = None
    result_display_start_time = None
    
    #Storing the gestures captured at the end of the countdown
    round_hand1 = "Unknown"
    round_hand2 = "Unknown"
    game_result = ""
    ready_start_time = None  # Track the time when both players are ready
    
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
        while cam.isOpened():
            success, frame = cam.read()
            if not success:
                print("Empty Frame")
                break
            
            game_result = ""
            hand1 = "Unknown"
            hand2 = "Unknown" 
            
            p1_ready = False
            p2_ready = False  
            
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            detected_hands = results.multi_hand_landmarks or []
            
            players = assign_players(detected_hands)
            for player_num, hand_landmarks in players:
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=hand_landmarks,
                    connections=mp_hands.HAND_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_hand_landmarks_style(),
                    connection_drawing_spec=mp_drawing_styles.get_default_hand_connections_style(),
                )
                
            
                if player_num == 1:
                    hand1 = hand_status(hand_landmarks)
                    p1_ready = is_ready_gesture(hand_landmarks)
                else:
                    hand2 = hand_status(hand_landmarks)
                    p2_ready = is_ready_gesture(hand_landmarks)
                    
            p1_stabilized_gesture = stabilize_gesture(p1_gesture_history, hand1)
            p2_stabilized_gesture = stabilize_gesture(p2_gesture_history, hand2)        
            
            #Waiting until players have stabilized gestures to start the countdown
            if game_state == "WAITING":
                game_result = "Show Open Hands to Start"
                
                if p1_ready and p2_ready:
                    if ready_start_time is None:
                        ready_start_time = time.monotonic()
                    elif time.monotonic()-ready_start_time >= READY_HOLD_TIME:
                        game_state ="COUNTDOWN"
                        countdown_start_time = time.monotonic()
                        ready_start_time = None
                        game_result = "Get Ready!!"
                        
                else:
                    ready_start_time = None    
                        
                    
            
            #Once the countdown starts, display the countdown timer and determine the game result when the countdown ends``  
            elif game_state == "COUNTDOWN":
                elapsed_time = time.monotonic() - countdown_start_time
                remaining_time = COUNT_DOWN - int(elapsed_time)
                
                if remaining_time > 0:
                    game_result = f"Countdown: {remaining_time}"
                else:
                    round_hand1 = p1_stabilized_gesture
                    round_hand2 = p2_stabilized_gesture
                    game_result = game_status(round_hand1, round_hand2)
                    game_state = "RESULT_DISPLAY"
                    result_display_start_time = time.monotonic()
            elif game_state == "RESULT_DISPLAY":
                elapsed_time = time.monotonic() - result_display_start_time
                game_result = game_status(round_hand1, round_hand2)
                if elapsed_time >= RESULT_DISPLAY_TIME:
                    game_state = "WAITING"
                    countdown_start_time = None
                    result_display_start_time = None
                    round_hand1 = "Unknown"
                    round_hand2 = "Unknown"
                    game_result = ""
            #The dark overlay panel for displaying the score and game status
            score_panel_background(frame)
            
            
            
            if "cannot" in game_result:
                status_color = RED
            elif game_state == "RESULT_DISPLAY":
                status_color = GREEN
            else:
                status_color = YELLOW
            
            

            #Display the hand gestures and game status on the frame
            cv2.putText(frame, f"Player 1: {p1_stabilized_gesture}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, P1_COLOUR, 2, cv2.LINE_AA)
            cv2.putText(frame, f"Player 2: {p2_stabilized_gesture}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.75, P2_COLOUR, 2, cv2.LINE_AA)
            cv2.putText(frame, f"Game Status: {game_result}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2, cv2.LINE_AA)
            #This finally displays the frame with the hand tracking and game status
            cv2.imshow("Hand Tracking , Now ROCK PAPER SCISSORS", frame)        
                    

           #Quit the program when esc is pressed
            if cv2.waitKey(27) == 27:  # ESC key
                break
    #Closing the video capture and destroying all windows
    cam.release()
    cv2.destroyAllWindows()
    
if __name__ == "__main__":
    run_hand_tracking()    

    