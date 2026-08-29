"""
GestureVolumeControl.py
-----------------------
A gesture-based volume control system using hand tracking and computer vision.

The program uses a webcam to detect the user's hand in real time. It tracks
the distance between the thumb tip and index finger tip - when the fingers are
pinched close together the volume decreases, and when spread apart the volume
increases. The system volume is adjusted live using the pycaw audio library.

Dependencies:
    - opencv-python (cv2)   : camera capture and frame rendering
    - cvzone / mediapipe    : hand landmark detection (via HandTrackingModule)
    - numpy                 : mapping pinch distance to volume range
    - pycaw                 : Windows audio endpoint control
    - comtypes              : Windows COM initialisation (required by pycaw)

Usage:
    Run this file directly. Need to make sure HandTrackingModule.py is in the same folder.
    Press Q to quit.

Authors: mua35
"""

import cv2       # OpenCV — handles webcam input and all on-screen drawing
import time      # Used to calculate and display frames per second (FPS)
import numpy as np  # Used for the interp() function to map value ranges

# comtypes must be initialised before pycaw is imported
# This sets up the Windows COM (Component Object Model) system that pycaw relies on
import comtypes
comtypes.CoInitialize()

# pycaw — Python Core Audio Windows library for controlling system volume
from pycaw.pycaw import AudioUtilities

# Import custom hand tracking class from the companion module
from HandTrackingModuleV2 import HandTracker


# --- Camera configuration ----------------------------------------------------------
CAMERA_ID = 0        # 0 = default webcam; change to 1 or 2 for external cameras
CAM_W     = 640      # capture width in pixels
CAM_H     = 480      # capture height in pixels

# --- Volume bar display coordinates (drawn on the left side of the frame) -------
BAR_X1, BAR_Y1 = 50, 150   # top-left corner of the bar outline
BAR_X2, BAR_Y2 = 85, 400   # bottom-right corner of the bar outline

# --- Pinch distance thresholds (in pixels) -----------------------------------------
# These define the hand gesture range that maps to 0–100% volume.
# Adjust these if your hand is closer/further from the camera than expected.
PINCH_MIN = 20    # distance at which volume = 0% (fingers almost touching)
PINCH_MAX = 200   # distance at which volume = 100% (fingers fully spread)


def get_volume_control():
    """
    Connect to the Windows audio endpoint and return the volume control object.

    Uses pycaw's AudioUtilities to locate the system's default speaker device,
    then accesses the EndpointVolume interface which allows reading and setting
    the master volume level in decibels (dB).

    Returns:
        tuple: (volume, min_vol, max_vol)
            - volume: the IAudioEndpointVolume COM object
            - min_vol (float): minimum volume level in dB (e.g. -65.25)
            - max_vol (float): maximum volume level in dB (always 0.0)

    Raises:
        Exception: if pycaw cannot access the audio device (e.g. no speakers found)
    """
    # Get the default audio output device (speakers/headphones)
    device = AudioUtilities.GetSpeakers()

    # Access the volume control interface directly
    # In pycaw 20251023+, EndpointVolume is a ready-made property on the device
    volume = device.EndpointVolume

    # GetVolumeRange() returns (minDB, maxDB, incrementDB)
    vol_range = volume.GetVolumeRange()
    min_vol = vol_range[0]  # typically around -65.25 dB
    max_vol = vol_range[1]  # always 0.0 dB (maximum)

    return volume, min_vol, max_vol


def draw_volume_bar(img, vol_pct, bar_top):
    """
    Draw a vertical volume indicator bar on the camera frame.

    The bar is drawn as a grey outline rectangle with a green filled section
    that grows taller as volume increases. The current volume percentage is
    shown as text below the bar.

    Args:
        img (numpy.ndarray): the current camera frame to draw on.
        vol_pct (float): the current volume as a percentage (0.0 to 100.0).
        bar_top (int): the Y pixel coordinate where the green fill starts.
                       Calculated by mapping vol_pct to the bar's pixel range.

    Returns:
        None: the frame is modified in place by OpenCV drawing functions.
    """
    # Draw the grey outline of the full bar (background)
    cv2.rectangle(img, (BAR_X1, BAR_Y1), (BAR_X2, BAR_Y2), (200, 200, 200), 2)

    # Draw the green filled portion representing current volume level
    cv2.rectangle(img, (BAR_X1, bar_top), (BAR_X2, BAR_Y2), (0, 255, 0), cv2.FILLED)

    # Display the volume percentage as text below the bar
    cv2.putText(img, f"{int(vol_pct)}%",
                (BAR_X1 - 5, BAR_Y2 + 30),
                cv2.FONT_HERSHEY_PLAIN, 1.5, (255, 255, 255), 2)


def main():
    """
    Main program loop for the gesture volume control system.

    Initialises the audio system and camera, then enters a continuous loop that:
        1. Reads a frame from the webcam
        2. Detects hand landmarks using HandTracker
        3. Measures the pinch distance between thumb tip and index finger tip
        4. Maps the pinch distance to a volume percentage
        5. Sets the Windows system volume accordingly
        6. Draws the volume bar and FPS counter on the frame
        7. Displays the annotated frame in a window

    Press Q at any time to exit the loop and close the program.
    """

    # --- Initialise audio control -----------------------------------------------------
    try:
        volume, min_vol, max_vol = get_volume_control()
        print(f"Audio ready. dB range: {min_vol:.1f} to {max_vol:.1f}")
    except Exception as e:
        # If audio fails, print the error and exit — no point running without it
        print(f"Audio setup error: {e}")
        return

    # --- Initialise webcam ------------------------------------------------------------
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)   # set frame width
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)  # set frame height

    # --- Initialise hand tracker ----------------------------------------------------------
    # detectionCon=0.75 means 75% confidence required before a hand is detected
    # maxHands=1 since we only need one hand for volume control
    tracker = HandTracker(detectionCon=0.75, maxHands=1)

    # --- Initial state variables ----------------------------------------------------------
    pTime   = 0       # previous frame timestamp (for FPS calculation)
    vol_pct = 50.0    # start display at 50% volume
    # Calculate the starting bar fill position (mapped from vol_pct to pixel Y)
    bar_top = int(np.interp(vol_pct, [0, 100], [BAR_Y2, BAR_Y1]))

    print("Gesture Volume Control is running.")
    print("Pinch fingers TOGETHER = volume down | SPREAD apart = volume up")
    print("Press Q to quit.")

    # --- Main loop ------------------------------------------------------------------
    while True:

        # Read the next frame from the webcam
        success, img = cap.read()
        if not success:
            # Camera read failed — usually means wrong CAMERA_ID
            print("Could not read from camera. Try changing CAMERA_ID.")
            break

        # Mirror the image horizontally so it feels like a mirror reflection
        # (makes hand gestures more intuitive for the user)
        img = cv2.flip(img, 1)

        # --- Hand detection --------------------------------------------------------
        # Pass the frame to the tracker — returns annotated frame and hand data
        img, hands = tracker.findHands(img, draw=True)

        if hands:
            # Get the 21 landmark positions for the first detected hand
            lmList, bbox, img = tracker.findPosition(img, draw=False)

            # Only proceed if we have enough landmarks (need at least index 8)
            if lmList and len(lmList) >= 9:

                # Measure pixel distance between thumb tip (4) and index tip (8)
                length, img, line_info = tracker.findDistance(
                    img, lmList, p1=4, p2=8
                )

                # --- Map pinch distance to volume percentage -----------------------
                # np.interp maps 'length' from [PINCH_MIN, PINCH_MAX]
                # onto the output range [0, 100]
                vol_pct = float(np.clip(
                    np.interp(length, [PINCH_MIN, PINCH_MAX], [0, 100]),
                    0, 100   # clamp to valid range — no negative or >100 values
                ))

                # Convert volume percentage to decibels for the audio API
                # The API expects dB, not %, so we map 0–100% → min_vol–max_vol dB
                vol_db = np.interp(vol_pct, [0, 100], [min_vol, max_vol])

                # Update the bar fill position based on new volume percentage
                bar_top = int(np.interp(vol_pct, [0, 100], [BAR_Y2, BAR_Y1]))

                # --- Apply the new volume to Windows audio system ---------------------
                volume.SetMasterVolumeLevel(vol_db, None)

                # --- Visual feedback at the midpoint between fingers -------------------
                if line_info:
                    cx, cy = line_info[4], line_info[5]  # midpoint coordinates

                    # Green dot = fingers nearly touching (low volume)
                    # Pink dot  = fingers spread apart (high volume)
                    color = (0, 255, 0) if length < PINCH_MIN * 1.5 else (255, 0, 255)
                    cv2.circle(img, (cx, cy), 12, color, cv2.FILLED)

        # --- Draw the volume bar on the frame ---------------------------------------
        draw_volume_bar(img, vol_pct, bar_top)

        # --- Calculate and display FPS --------------------------------------------------
        cTime = time.time()                    # current timestamp
        fps   = 1 / (cTime - pTime + 1e-9)    # +1e-9 prevents division by zero
        pTime = cTime                          # save timestamp for next frame
        cv2.putText(img, f"FPS: {int(fps)}", (CAM_W - 130, 40),
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 2)

        # --- Title label at top centre of frame --------------------------------------
        cv2.putText(img, "Gesture Volume", (CAM_W // 2 - 110, 35),
                    cv2.FONT_HERSHEY_PLAIN, 2, (0, 200, 255), 2)

        # --- Show the final annotated frame ------------------------------------------
        cv2.imshow("Gesture Volume Control", img)

        # Exit the loop when the user presses Q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # --- Cleanup -------------------------------------------------------------------
    cap.release()              # release the webcam resource
    cv2.destroyAllWindows()    # close all OpenCV display windows
    print("Program closed.")


# --- Entry point ---------------------------------------------------------
# Only run main() if this script is executed directly,
# not if it is imported as a module by another script
if __name__ == "__main__":
    main()