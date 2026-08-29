"""
HandTrackingModule.py
---------------------
A reusable hand-tracking module built on top of cvzone's HandTrackingModule.

This module provides a HandTracker class that wraps cvzone's HandDetector,
offering simplified methods for detecting hands, retrieving landmark positions,
and calculating distances between landmarks.

Dependencies:
    - opencv-python (cv2)
    - cvzone
    - mediapipe (used internally by cvzone)

Usage:
    Import this module into main script:
        from HandTrackingModule import HandTracker

    Or run directly to test hand detection with live FPS display.

Authors: mua35
"""

import cv2       # OpenCV — used for camera capture and drawing on frames
import time      # Used to calculate FPS (frames per second)
import math      # Used for distance calculation between landmarks
import cvzone    # High-level computer vision library built on MediaPipe
from cvzone.HandTrackingModule import HandDetector  # cvzone's built-in hand detector


class HandTracker:
    """
    A wrapper class around cvzone's HandDetector.

    Provides three core methods:
        - findHands()    : detect hands in a frame and optionally draw skeleton
        - findPosition() : return a list of landmark coordinates for a given hand
        - findDistance() : calculate the pixel distance between two landmarks

    Attributes:
        detector (HandDetector): the underlying cvzone hand detection object
        hands (list): the most recently detected list of hand data dictionaries
    """

    def __init__(self, mode=False, maxHands=2, detectionCon=0.7, trackCon=0.5):
        """
        Initialise the HandTracker with detection settings.

        Args:
            mode (bool): if True, treats every frame as a static image (slower).
                         if False, optimises for video streams (faster tracking).
            maxHands (int): maximum number of hands to detect simultaneously.
            detectionCon (float): minimum confidence threshold for initial detection (0-1).
            trackCon (float): minimum confidence threshold for continued tracking (0-1).
        """
        # Create the underlying cvzone HandDetector with the given settings
        self.detector = HandDetector(
            staticMode=mode,
            maxHands=maxHands,
            detectionCon=detectionCon,
            minTrackCon=trackCon,
        )

        self.hands = []   # stores the latest detected hand data

    def findHands(self, img, draw=True):
        """
        Detect hands in the given image frame.

        Passes the frame through cvzone's hand detector. If draw=True,
        the hand skeleton and bounding box are drawn directly onto the frame.

        Args:
            img (numpy.ndarray): the camera frame to process (BGR format from OpenCV).
            draw (bool): whether to draw the hand landmarks and connections on the frame.

        Returns:
            tuple: (img, hands)
                - img (numpy.ndarray): the frame, with drawings if draw=True
                - hands (list): list of detected hand dictionaries from cvzone,
                                each containing 'lmList', 'bbox', 'type', etc.
        """
        # Run detection — cvzone returns the annotated image and hand data
        self.hands, img = self.detector.findHands(img, draw=draw)
        return img, self.hands

    def findPosition(self, img, handNo=0, draw=True):
        """
        Extract the landmark positions for a specific detected hand.

        Each landmark is a point on the hand (e.g. fingertip, knuckle, wrist).
        MediaPipe defines 21 landmarks per hand, numbered 0–20.

        Args:
            img (numpy.ndarray): the current camera frame.
            handNo (int): which hand to read (0 = first detected, 1 = second, etc.)
            draw (bool): if True, draws a dot on each landmark position.

        Returns:
            tuple: (lmList, bbox, img)
                - lmList (list): list of [x, y, z] for each of the 21 landmarks
                - bbox (dict): bounding box of the hand with keys x, y, w, h
                - img (numpy.ndarray): frame with landmark dots drawn if draw=True
        """
        lmList = []  # will hold the 21 landmark positions
        bbox = {}    # will hold the bounding box around the hand

        # Only proceed if at least one hand was detected and handNo is valid
        if self.hands and handNo < len(self.hands):
            hand = self.hands[handNo]
            lmList = hand["lmList"]  # list of [x, y, z] landmark coordinates
            bbox   = hand["bbox"]    # bounding box dict: {x, y, w, h}

            if draw:
                # Draw a small circle on every landmark point
                for idx, lm in enumerate(lmList):
                    cx, cy = lm[0], lm[1]
                    cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

        return lmList, bbox, img

    def findDistance(self, img, lmList, p1=4, p2=8, draw=True):
        """
        Calculate the straight-line pixel distance between two hand landmarks.

        By default, measures between landmark 4 (thumb tip) and landmark 8
        (index finger tip) — the key gesture for volume control.

        Landmark reference (MediaPipe 21-point hand model):
            0  = wrist
            4  = thumb tip
            8  = index finger tip
            12 = middle finger tip
            16 = ring finger tip
            20 = pinky tip

        Args:
            img (numpy.ndarray): the current camera frame.
            lmList (list): landmark list returned by findPosition().
            p1 (int): index of the first landmark (default 4 = thumb tip).
            p2 (int): index of the second landmark (default 8 = index tip).
            draw (bool): if True, draws the line and endpoint circles on the frame.

        Returns:
            tuple: (length, img, lineInfo)
                - length (float): pixel distance between the two landmarks
                - img (numpy.ndarray): frame with drawings if draw=True
                - lineInfo (list): [x1, y1, x2, y2, cx, cy] where cx/cy is midpoint
        """
        # Guard: return zero if landmarks are missing or indices are out of range
        if not lmList or p1 >= len(lmList) or p2 >= len(lmList):
            return 0, img, []

        # Extract pixel coordinates of the two landmarks
        x1, y1 = lmList[p1][0], lmList[p1][1]  # first point (e.g. thumb tip)
        x2, y2 = lmList[p2][0], lmList[p2][1]  # second point (e.g. index tip)

        # Calculate the midpoint between the two landmarks
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        # Calculate Euclidean distance using Pythagoras
        length = math.hypot(x2 - x1, y2 - y1)

        if draw:
            # Draw circles at each landmark and a line connecting them
            cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)  # point 1
            cv2.circle(img, (x2, y2), 10, (255, 0, 255), cv2.FILLED)  # point 2
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)       # connecting line
            cv2.circle(img, (cx, cy), 10, (255, 0, 255), cv2.FILLED)  # midpoint

        return length, img, [x1, y1, x2, y2, cx, cy]


# ============================================================
# Standalone test — run this file directly to verify tracking
# ============================================================
if __name__ == "__main__":
    """
    Quick test mode.
    Opens the webcam and displays the hand tracking overlay with FPS counter.
    Press Q to quit.
    """

    cap = cv2.VideoCapture(0)   # open the default webcam
    tracker = HandTracker(detectionCon=0.8)
    pTime = 0  # previous timestamp for FPS calculation

    print("Hand Tracking Module test — press Q to quit")

    while True:
        success, img = cap.read()  # read one frame from the camera
        if not success:
            print("Could not access camera.")
            break

        # Detect hands and draw skeleton on the frame
        img, hands = tracker.findHands(img)

        if hands:
            # Get landmark positions for the first detected hand
            lmList, bbox, img = tracker.findPosition(img)

            if lmList:
                # Print thumb tip and index tip coordinates to console
                print(f"Thumb tip: {lmList[4][:2]}   Index tip: {lmList[8][:2]}")

        # --- FPS calculation and display --------------------------------------------
        cTime = time.time()               # current timestamp
        fps = 1 / (cTime - pTime + 1e-9)  # avoid division by zero with small offset
        pTime = cTime                     # update previous timestamp

        cv2.putText(img, f"FPS: {int(fps)}", (10, 50),
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)

        cv2.imshow("Hand Tracking Test", img)

        # Exit loop when Q is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release camera and close all OpenCV windows
    cap.release()
    cv2.destroyAllWindows()