import cv2
import mediapipe as mp
import pyautogui
import numpy as np
from collections import deque
import time
import math

# =============================================================================
# CONFIGURATION AND INITIALIZATION
# =============================================================================

# PyAutoGUI safety settings for smooth operation
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.001

# Screen dimensions
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

# Camera settings
CAM_WIDTH, CAM_HEIGHT = 640, 480

# Gesture cooldown settings (in seconds)
CLICK_COOLDOWN = 0.3
SCROLL_COOLDOWN = 0.25  # Increased for better control
ZOOM_COOLDOWN = 0.2

# Minimum frames required to confirm a gesture
MIN_GESTURE_FRAMES = 2

# Distance thresholds for finger touch detection
TOUCH_THRESHOLD = 0.05  # Normalized distance for touch detection
ZOOM_SENSITIVITY = 300  # Pixel distance change for zoom detection

# Smoothing settings
SMOOTHING_FRAMES = 5  # Number of frames for moving average
CURSOR_ACCELERATION = 1.2  # Cursor movement acceleration factor
DAMPING_FACTOR = 0.7  # Reduces jitter

# Extended tracking range - maps hand movement to full screen even at edges
TRACKING_MARGIN = 0.15  # Allows 15% margin beyond normal bounds
X_SCALE = 1.0 + (2 * TRACKING_MARGIN)  # Expand X range
Y_SCALE = 1.0 + (2 * TRACKING_MARGIN)  # Expand Y range

# =============================================================================
# ONE EURO FILTER FOR ULTRA-SMOOTH TRACKING
# =============================================================================

class OneEuroFilter:
    """
    One Euro Filter for smooth tracking with low latency.
    Reduces jitter while maintaining responsiveness.
    """
    def __init__(self, min_cutoff=1.0, beta=0.007, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None
    
    def __call__(self, x, t=None):
        if t is None:
            t = time.time()
        
        if self.x_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x
        
        # Calculate time difference
        dt = t - self.t_prev
        if dt <= 0:
            dt = 0.001
        
        # Calculate derivative
        dx = (x - self.x_prev) / dt
        
        # Smooth derivative
        edx = self._smooth(dx, self.dx_prev, self._alpha(dt, self.d_cutoff))
        
        # Calculate cutoff frequency
        cutoff = self.min_cutoff + self.beta * abs(edx)
        
        # Smooth signal
        result = self._smooth(x, self.x_prev, self._alpha(dt, cutoff))
        
        # Update state
        self.x_prev = result
        self.dx_prev = edx
        self.t_prev = t
        
        return result
    
    def _alpha(self, dt, cutoff):
        """Calculate smoothing factor"""
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)
    
    def _smooth(self, x, x_prev, alpha):
        """Exponential smoothing"""
        return alpha * x + (1 - alpha) * x_prev

# =============================================================================
# GESTURE STATE MANAGER
# =============================================================================

class GestureStateManager:
    """
    Manages gesture states, debouncing, and cooldowns to prevent
    accidental triggers and ensure stable gesture recognition.
    """
    def __init__(self):
        self.gesture_counters = {
            'left_click': 0,
            'right_click': 0,
            'scroll_up': 0,
            'scroll_down': 0,
            'zoom_in': 0,
            'zoom_out': 0
        }
        self.last_gesture_time = {key: 0 for key in self.gesture_counters}
        self.current_gesture = None
    
    def update_gesture(self, gesture_name, detected, cooldown_time):
        """
        Update gesture state with frame counting and cooldown management.
        Returns True if gesture should be executed.
        """
        current_time = time.time()
        
        if detected:
            self.gesture_counters[gesture_name] += 1
            
            # Check if minimum frames reached and cooldown expired
            if (self.gesture_counters[gesture_name] >= MIN_GESTURE_FRAMES and
                current_time - self.last_gesture_time[gesture_name] > cooldown_time):
                
                # Execute gesture
                self.last_gesture_time[gesture_name] = current_time
                self.gesture_counters[gesture_name] = 0
                self.current_gesture = gesture_name
                return True
        else:
            # Reset counter if gesture not detected
            self.gesture_counters[gesture_name] = 0
        
        return False
    
    def reset_all(self):
        """Reset all gesture counters"""
        for key in self.gesture_counters:
            self.gesture_counters[key] = 0

# =============================================================================
# HAND TRACKING AND CURSOR CONTROL
# =============================================================================

class VirtualMouse:
    """
    Main class for AI-powered virtual mouse with advanced gesture recognition.
    Handles hand detection, gesture recognition, and cursor control.
    """
    def __init__(self):
        # MediaPipe hands initialization
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,  # Lower threshold for better edge detection
            min_tracking_confidence=0.5    # Lower threshold for continuous tracking
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Smoothing filters for cursor movement
        self.filter_x = OneEuroFilter(min_cutoff=1.0, beta=0.007)
        self.filter_y = OneEuroFilter(min_cutoff=1.0, beta=0.007)
        
        # Moving average buffers for additional smoothing
        self.cursor_buffer_x = deque(maxlen=SMOOTHING_FRAMES)
        self.cursor_buffer_y = deque(maxlen=SMOOTHING_FRAMES)
        
        # Previous cursor position for velocity calculation
        self.prev_cursor_x = SCREEN_WIDTH // 2
        self.prev_cursor_y = SCREEN_HEIGHT // 2
        
        # Gesture state manager
        self.gesture_manager = GestureStateManager()
        
        # Zoom tracking
        self.prev_zoom_distance = None
        
        # Depth normalization (z-axis tracking for forward/backward movement)
        self.depth_buffer = deque(maxlen=10)
        self.base_depth = None
        
        print("✅ Virtual Mouse initialized successfully!")
        print(f"📺 Screen resolution: {SCREEN_WIDTH}x{SCREEN_HEIGHT}")
        print(f"🎥 Camera resolution: {CAM_WIDTH}x{CAM_HEIGHT}")
    
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points (normalized coordinates)"""
        return math.sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2)
    
    def calculate_pixel_distance(self, point1, point2, frame_shape):
        """Calculate pixel distance between two points"""
        h, w = frame_shape[:2]
        x1, y1 = int(point1.x * w), int(point1.y * h)
        x2, y2 = int(point2.x * w), int(point2.y * h)
        return math.sqrt((x1 - x2)**2 + (y1 - y2)**2)
    
    def normalize_depth(self, landmarks):
        """
        Normalize hand depth to reduce jitter from forward/backward movement.
        Uses z-coordinate of wrist landmark.
        """
        wrist_z = landmarks[0].z
        self.depth_buffer.append(wrist_z)
        
        if self.base_depth is None and len(self.depth_buffer) >= 5:
            self.base_depth = np.mean(self.depth_buffer)
        
        return self.base_depth if self.base_depth else wrist_z
    
    def get_smooth_cursor_position(self, thumb_tip, frame_shape):
        """
        Calculate smooth cursor position using One Euro Filter and moving average.
        Applies acceleration and damping for natural movement.
        Extended range mapping to reach corners without lifting hand too much.
        Now uses thumb for cursor control.
        """
        h, w = frame_shape[:2]
        
        # Convert normalized coordinates to screen coordinates with extended range
        # Apply scaling to allow reaching edges and corners with less hand movement
        normalized_x = (thumb_tip.x - 0.5) * X_SCALE + 0.5
        normalized_y = (thumb_tip.y - 0.5) * Y_SCALE + 0.5
        
        # Map to screen coordinates
        raw_x = int(normalized_x * SCREEN_WIDTH)
        raw_y = int(normalized_y * SCREEN_HEIGHT)
        
        # Apply One Euro Filter
        current_time = time.time()
        filtered_x = self.filter_x(raw_x, current_time)
        filtered_y = self.filter_y(raw_y, current_time)
        
        # Add to moving average buffer
        self.cursor_buffer_x.append(filtered_x)
        self.cursor_buffer_y.append(filtered_y)
        
        # Calculate moving average
        smooth_x = np.mean(self.cursor_buffer_x)
        smooth_y = np.mean(self.cursor_buffer_y)
        
        # Apply acceleration based on velocity
        dx = smooth_x - self.prev_cursor_x
        dy = smooth_y - self.prev_cursor_y
        velocity = math.sqrt(dx**2 + dy**2)
        
        if velocity > 10:  # Apply acceleration for larger movements
            smooth_x = self.prev_cursor_x + dx * CURSOR_ACCELERATION
            smooth_y = self.prev_cursor_y + dy * CURSOR_ACCELERATION
        
        # Apply damping to reduce jitter
        final_x = self.prev_cursor_x * (1 - DAMPING_FACTOR) + smooth_x * DAMPING_FACTOR
        final_y = self.prev_cursor_y * (1 - DAMPING_FACTOR) + smooth_y * DAMPING_FACTOR
        
        # Clamp to screen boundaries
        final_x = max(0, min(SCREEN_WIDTH - 1, final_x))
        final_y = max(0, min(SCREEN_HEIGHT - 1, final_y))
        
        # Update previous position
        self.prev_cursor_x = final_x
        self.prev_cursor_y = final_y
        
        return int(final_x), int(final_y)
    
    def detect_left_click(self, landmarks):
        """
        Detect left click: thumb tip touching index finger tip.
        Returns True if touch detected.
        """
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        
        distance = self.calculate_distance(thumb_tip, index_tip)
        return distance < TOUCH_THRESHOLD
    
    def detect_right_click(self, landmarks):
        """
        Detect right click: thumb tip touching pinky tip.
        Returns True if touch detected.
        """
        thumb_tip = landmarks[4]
        pinky_tip = landmarks[20]
        
        distance = self.calculate_distance(thumb_tip, pinky_tip)
        return distance < TOUCH_THRESHOLD
    
    def detect_all_fingers_extended(self, landmarks):
        """
        Check if all five fingers are extended (open hand).
        Compares fingertip positions with their respective base joints.
        More lenient thresholds for reliable detection at screen edges.
        """
        # Finger tip landmarks: thumb(4), index(8), middle(12), ring(16), pinky(20)
        # Finger base landmarks: thumb(2), index(6), middle(10), ring(14), pinky(18)
        finger_tips = [4, 8, 12, 16, 20]
        finger_bases = [2, 6, 10, 14, 18]
        
        extended_count = 0
        
        for tip, base in zip(finger_tips, finger_bases):
            # Check if fingertip is above base (extended) with lenient threshold
            if landmarks[tip].y < landmarks[base].y + 0.02:  # More forgiving
                extended_count += 1
        
        # Require 4 out of 5 fingers to be more reliable
        return extended_count >= 4
    
    def detect_scroll_direction(self, landmarks):
        """
        Detect scroll direction when all fingers are extended.
        Returns 'up', 'down', or None based on hand orientation.
        Uses wrist-to-middle-finger vector for more reliable direction detection.
        """
        if not self.detect_all_fingers_extended(landmarks):
            return None
        
        # Use wrist and middle finger tip for direction detection
        wrist = landmarks[0]
        middle_tip = landmarks[12]
        middle_mcp = landmarks[9]  # Middle finger base knuckle
        
        # Calculate the angle of hand orientation
        # Vector from wrist to middle finger tip
        dy = middle_tip.y - wrist.y
        dx = middle_tip.x - wrist.x
        
        # Calculate angle in degrees
        angle = math.degrees(math.atan2(dy, dx))
        
        # Determine scroll direction based on angle
        # Vertical upward: angle near -90 degrees
        # Vertical downward: angle near 90 degrees
        if -120 < angle < -60:  # Hand pointing upward (roughly vertical up)
            return 'up'
        elif 60 < angle < 120:  # Hand pointing downward (roughly vertical down)
            return 'down'
        
        return None
    
    def detect_zoom_gesture(self, left_landmarks, right_landmarks, frame_shape):
        """
        Detect zoom in/out using both hands' thumbs.
        Returns 'in', 'out', or None based on thumb distance change.
        """
        if left_landmarks is None or right_landmarks is None:
            self.prev_zoom_distance = None
            return None
        
        left_thumb = left_landmarks[4]
        right_thumb = right_landmarks[4]
        
        current_distance = self.calculate_pixel_distance(left_thumb, right_thumb, frame_shape)
        
        if self.prev_zoom_distance is None:
            self.prev_zoom_distance = current_distance
            return None
        
        distance_change = current_distance - self.prev_zoom_distance
        
        # Detect zoom based on distance change threshold
        if distance_change > ZOOM_SENSITIVITY:
            self.prev_zoom_distance = current_distance
            return 'in'
        elif distance_change < -ZOOM_SENSITIVITY:
            self.prev_zoom_distance = current_distance
            return 'out'
        
        self.prev_zoom_distance = current_distance
        return None
    
    def execute_left_click(self):
        """Execute left mouse click"""
        pyautogui.click()
        print("🖱️  LEFT CLICK")
    
    def execute_right_click(self):
        """Execute right mouse click"""
        pyautogui.rightClick()
        print("🖱️  RIGHT CLICK")
    
    def execute_scroll(self, direction):
        """Execute mouse scroll"""
        scroll_amount = 5 if direction == 'up' else -5  # Increased scroll amount
        pyautogui.scroll(scroll_amount)
        print(f"📜 SCROLL {direction.upper()}")
    
    def execute_zoom(self, direction):
        """Execute zoom using Ctrl + Mouse wheel"""
        pyautogui.keyDown('ctrl')
        scroll_amount = 2 if direction == 'in' else -2
        pyautogui.scroll(scroll_amount)
        pyautogui.keyUp('ctrl')
        print(f"🔍 ZOOM {direction.upper()}")
    
    def draw_landmarks_and_info(self, frame, hand_landmarks, handedness, cursor_pos=None):
        """
        Draw hand landmarks and gesture information on frame.
        Provides visual feedback for detected gestures.
        """
        # Draw hand skeleton
        self.mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            self.mp_hands.HAND_CONNECTIONS,
            self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            self.mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2)
        )
        
        # Draw hand label (Left/Right)
        h, w = frame.shape[:2]
        wrist = hand_landmarks.landmark[0]
        text_x, text_y = int(wrist.x * w), int(wrist.y * h) - 20
        cv2.putText(frame, handedness, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Draw cursor position indicator
        if cursor_pos:
            cv2.circle(frame, (int(w * (1 - cursor_pos[0] / SCREEN_WIDTH)),
                              int(h * cursor_pos[1] / SCREEN_HEIGHT)),
                      10, (0, 255, 255), -1)
    
    def process_frame(self, frame):
        """
        Main processing function for each frame.
        Detects hands, recognizes gestures, and controls cursor.
        """
        frame = cv2.flip(frame, 1)  # Mirror effect
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        left_hand_landmarks = None
        right_hand_landmarks = None
        cursor_pos = None
        
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                hand_label = handedness.classification[0].label
                
                # Normalize depth for this hand
                self.normalize_depth(hand_landmarks.landmark)
                
                # Separate left and right hands
                if hand_label == "Left":
                    left_hand_landmarks = hand_landmarks.landmark
                    self.draw_landmarks_and_info(frame, hand_landmarks, "Left Hand")
                else:
                    right_hand_landmarks = hand_landmarks.landmark
                    self.draw_landmarks_and_info(frame, hand_landmarks, "Right Hand")
            
            # Use right hand for cursor control (fallback to left if right not available)
            control_hand = right_hand_landmarks if right_hand_landmarks else left_hand_landmarks
            
            if control_hand:
                # Move cursor based on thumb position
                thumb_tip = control_hand[4]
                cursor_pos = self.get_smooth_cursor_position(thumb_tip, frame.shape)
                pyautogui.moveTo(cursor_pos[0], cursor_pos[1], duration=0)
                
                # Detect and execute gestures
                
                # Left Click Detection
                if self.detect_left_click(control_hand):
                    if self.gesture_manager.update_gesture('left_click', True, CLICK_COOLDOWN):
                        self.execute_left_click()
                else:
                    self.gesture_manager.update_gesture('left_click', False, CLICK_COOLDOWN)
                
                # Right Click Detection
                if self.detect_right_click(control_hand):
                    if self.gesture_manager.update_gesture('right_click', True, CLICK_COOLDOWN):
                        self.execute_right_click()
                else:
                    self.gesture_manager.update_gesture('right_click', False, CLICK_COOLDOWN)
                
                # Scroll Detection
                scroll_dir = self.detect_scroll_direction(control_hand)
                if scroll_dir == 'up':
                    if self.gesture_manager.update_gesture('scroll_up', True, SCROLL_COOLDOWN):
                        self.execute_scroll('up')
                else:
                    self.gesture_manager.update_gesture('scroll_up', False, SCROLL_COOLDOWN)
                
                if scroll_dir == 'down':
                    if self.gesture_manager.update_gesture('scroll_down', True, SCROLL_COOLDOWN):
                        self.execute_scroll('down')
                else:
                    self.gesture_manager.update_gesture('scroll_down', False, SCROLL_COOLDOWN)
            
            # Zoom Detection (requires both hands)
            zoom_dir = self.detect_zoom_gesture(left_hand_landmarks, right_hand_landmarks, frame.shape)
            if zoom_dir == 'in':
                if self.gesture_manager.update_gesture('zoom_in', True, ZOOM_COOLDOWN):
                    self.execute_zoom('in')
            else:
                self.gesture_manager.update_gesture('zoom_in', False, ZOOM_COOLDOWN)
            
            if zoom_dir == 'out':
                if self.gesture_manager.update_gesture('zoom_out', True, ZOOM_COOLDOWN):
                    self.execute_zoom('out')
            else:
                self.gesture_manager.update_gesture('zoom_out', False, ZOOM_COOLDOWN)
        else:
            # No hands detected - reset gesture counters
            self.gesture_manager.reset_all()
            self.prev_zoom_distance = None
        
        # Display current gesture state
        gesture_text = f"Gesture: {self.gesture_manager.current_gesture or 'None'}"
        cv2.putText(frame, gesture_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        return frame

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """
    Main execution function.
    Initializes camera, creates VirtualMouse instance, and runs main loop.
    """
    print("🚀 Starting AI Virtual Mouse...")
    print("📋 Gesture Controls:")
    print("   • Left Click: Thumb + Index touch")
    print("   • Right Click: Thumb + Pinky touch")
    print("   • Scroll Up: All 5 fingers extended upward")
    print("   • Scroll Down: All 5 fingers extended downward")
    print("   • Zoom In: Both hands' thumbs moving apart")
    print("   • Zoom Out: Both hands' thumbs moving closer")
    print("\n⌨️  Press 'q' to quit\n")
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 60)  # Request high FPS
    
    if not cap.isOpened():
        print("❌ Error: Could not open camera")
        return
    
    # Create VirtualMouse instance
    virtual_mouse = VirtualMouse()
    
    # FPS calculation variables
    fps_counter = 0
    fps_start_time = time.time()
    current_fps = 0
    
    print("✅ Camera initialized. Virtual Mouse is active!\n")
    
    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("⚠️  Warning: Failed to read frame")
                continue
            
            # Process frame and detect gestures
            processed_frame = virtual_mouse.process_frame(frame)
            
            # Calculate and display FPS
            fps_counter += 1
            if time.time() - fps_start_time >= 1.0:
                current_fps = fps_counter
                fps_counter = 0
                fps_start_time = time.time()
            
            cv2.putText(processed_frame, f"FPS: {current_fps}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display instructions on frame
            cv2.putText(processed_frame, "Press 'q' to quit", (10, CAM_HEIGHT - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show frame
            cv2.imshow('AI Virtual Mouse - Gesture Control', processed_frame)
            
            # Check for quit command
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n👋 Shutting down Virtual Mouse...")
                break
    
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("✅ Virtual Mouse stopped successfully!")

if __name__ == "__main__":
    main()
