import mediapipe as mp
print(f"MediaPipe version: {mp.__version__}")
try:
    print(f"Solultions: {dir(mp.solutions)}")
except AttributeError as e:
    print(f"Error: {e}")

try:
    import mediapipe.python.solutions.pose as mp_pose
    print("Sucessfully imported mediapipe.python.solutions.pose")
except ImportError as e:
    print(f"ImportError: {e}")
