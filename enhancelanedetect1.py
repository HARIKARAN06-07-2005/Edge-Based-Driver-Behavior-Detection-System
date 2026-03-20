import cv2
import numpy as np
from collections import deque

# -------------------
# Configuration
# -------------------
VIDEO_PATH = "C:/Users/harik/OneDrive/Desktop/tailgating_project/testrun2.mp4"
HISTORY_LEN = 6                # number of frames to smooth over
SAMPLE_Y_FRAC_START = 0.95     # start y (bottom) as fraction of frame height
SAMPLE_Y_FRAC_END = 0.62       # end y (top of trapezoid) as fraction of frame height
NUM_SAMPLE_Y = 50
MIN_POINTS_TO_ACCEPT = 15      # minimum line points per side to consider valid
XM_PER_PIX_BASE = 3.7          # lane width in meters approx
LANE_WIDTH_PIX_FRAC = 0.76     # fraction of frame width that lane width occupies approx
INVASION_MARGIN_PIX = 20       # pixels margin for invasion detection
# -------------------

def adaptive_color_mask(frame):
    """Adaptive HSV mask for yellow + white lines with some illumination normalization."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Improve contrast on V channel
    v = hsv[:, :, 2]
    v_eq = cv2.equalizeHist(v)
    hsv[:, :, 2] = v_eq

    # Yellow mask
    lower_yellow = np.array([15, 80, 80])
    upper_yellow = np.array([35, 255, 255])
    mask_y = cv2.inRange(hsv, lower_yellow, upper_yellow)

    # White mask (keep a slightly relaxed saturation to allow reflective paint)
    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 50, 255])
    mask_w = cv2.inRange(hsv, lower_white, upper_white)

    mask = cv2.bitwise_or(mask_y, mask_w)

    # Morphological cleaning
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    return mask

def region_of_interest_mask(img):
    """Return single-channel mask with trapezoidal ROI (values 0/255)."""
    h, w = img.shape[:2]
    polygons = np.array([[
        (int(0.12 * w), h),
        (int(0.44 * w), int(SAMPLE_Y_FRAC_END * h)),
        (int(0.56 * w), int(SAMPLE_Y_FRAC_END * h)),
        (int(0.88 * w), h)
    ]], dtype=np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, polygons, 255)
    return mask

def extract_line_points_from_hough(lines, img_shape):
    """From Hough lines, extract left & right candidate points (x,y) lists."""
    if lines is None:
        return [], []
    h, w = img_shape[:2]
    center_x = w // 2
    left_pts = []
    right_pts = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1 + 1e-6)
        # Only consider fairly steep lines (not horizontal)
        if slope < -0.4 and x1 < center_x and x2 < center_x:
            left_pts.append((x1, y1))
            left_pts.append((x2, y2))
        elif slope > 0.4 and x1 > center_x and x2 > center_x:
            right_pts.append((x1, y1))
            right_pts.append((x2, y2))
    return left_pts, right_pts

def fit_poly_to_points(points, degree=2):
    """Return polynomial coefficients fitting x = f(y) for given points (x,y)."""
    if len(points) < 3:
        return None
    pts = np.array(points)
    x = pts[:, 0]
    y = pts[:, 1]
    try:
        coeffs = np.polyfit(y, x, degree)
        return coeffs  # order: a, b, c  (for degree=2)
    except np.RankWarning:
        return None
    except Exception:
        return None

def eval_poly(coeffs, y_vals):
    """Evaluate polynomial (coeffs from np.polyfit with y input) to get x values."""
    if coeffs is None:
        return None
    deg = len(coeffs) - 1
    # np.polyval uses highest-power-first ordering
    return np.polyval(coeffs, y_vals)

class SmoothedLane:
    """Holds history of x-samples at fixed y positions and provides smoothed x-values."""
    def __init__(self, maxlen=HISTORY_LEN, num_y=NUM_SAMPLE_Y):
        self.history = deque(maxlen=maxlen)
        self.num_y = num_y

    def add(self, x_vals):
        """Add a new x-sample array (length num_y)."""
        if x_vals is None:
            # push a None marker to allow history to age
            self.history.append(None)
        else:
            self.history.append(np.array(x_vals))

    def get_smoothed(self):
        """Return average x-values across history ignoring None entries, or None."""
        arrays = [a for a in self.history if a is not None]
        if not arrays:
            return None
        stacked = np.vstack(arrays)
        return np.mean(stacked, axis=0)

class LaneInvasionTracker:
    def __init__(self, frame_width, margin=INVASION_MARGIN_PIX):
        self.frame_width = frame_width
        self.margin = margin
        self.left_invasion_count = 0
        self.right_invasion_count = 0
        self.in_left_lane = False
        self.in_right_lane = False

    def update(self, left_x_at_bottom, right_x_at_bottom):
        car_x = self.frame_width // 2
        left_x = left_x_at_bottom
        right_x = right_x_at_bottom

        if left_x is None or right_x is None:
            self.in_left_lane = False
            self.in_right_lane = False
            return

        # Left invasion: car center is significantly left of left lane line
        if car_x < (left_x - self.margin) and not self.in_left_lane:
            self.left_invasion_count += 1
            self.in_left_lane = True
        elif car_x >= (left_x + self.margin):
            self.in_left_lane = False

        # Right invasion: car center is significantly right of right lane line
        if car_x > (right_x + self.margin) and not self.in_right_lane:
            self.right_invasion_count += 1
            self.in_right_lane = True
        elif car_x <= (right_x - self.margin):
            self.in_right_lane = False

    def display_counts(self, img):
        cv2.putText(img, f"Left Lane Invasions: {self.left_invasion_count}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.putText(img, f"Right Lane Invasions: {self.right_invasion_count}", (20, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

def calculate_distances_from_center(left_x, right_x, frame_width):
    if left_x is None or right_x is None:
        return None, None
    xm_per_pix = XM_PER_PIX_BASE / (frame_width * LANE_WIDTH_PIX_FRAC)
    car_x = frame_width // 2
    dist_left = (car_x - left_x) * xm_per_pix
    dist_right = (right_x - car_x) * xm_per_pix
    return dist_left, dist_right

# -------------------
# Main Detector Class
# -------------------
class LaneDetector:
    def __init__(self, frame_shape):
        h, w = frame_shape[:2]
        self.h = h
        self.w = w

        # Precompute y sample positions from bottom up to ROI top
        y_start = int(SAMPLE_Y_FRAC_START * h)
        y_end = int(SAMPLE_Y_FRAC_END * h)
        self.y_vals = np.linspace(y_start, y_end, NUM_SAMPLE_Y)

        self.left_smoothed = SmoothedLane(maxlen=HISTORY_LEN, num_y=NUM_SAMPLE_Y)
        self.right_smoothed = SmoothedLane(maxlen=HISTORY_LEN, num_y=NUM_SAMPLE_Y)

        self.prev_left_x = None
        self.prev_right_x = None

        self.invasion_tracker = LaneInvasionTracker(w)

    def process_frame(self, frame):
        vis = frame.copy()
        mask = adaptive_color_mask(frame)

        # Blur + Canny
        blur = cv2.GaussianBlur(mask, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)

        # Apply ROI
        roi_mask = region_of_interest_mask(edges)
        cropped_edges = cv2.bitwise_and(edges, roi_mask)

        # Hough lines
        lines = cv2.HoughLinesP(cropped_edges, rho=1, theta=np.pi/180, threshold=30,
                                minLineLength=40, maxLineGap=120)

        left_pts, right_pts = extract_line_points_from_hough(lines, frame.shape)

        # Convert sets of points into x samples along y_vals: we compute x at each y by interpolation
        left_x_samples = self._generate_x_samples_from_points(left_pts)
        right_x_samples = self._generate_x_samples_from_points(right_pts)

        # Add to smoothing history
        self.left_smoothed.add(left_x_samples if left_x_samples is not None else None)
        self.right_smoothed.add(right_x_samples if right_x_samples is not None else None)

        left_x_avg = self.left_smoothed.get_smoothed()
        right_x_avg = self.right_smoothed.get_smoothed()

        # If we have averages, fit polynomials for drawing (x = f(y))
        left_fit_coeffs = None
        right_fit_coeffs = None

        if left_x_avg is not None and np.count_nonzero(~np.isnan(left_x_avg)) >= MIN_POINTS_TO_ACCEPT:
            # fit polynomial x = f(y) to smoothed x positions
            valid_idx = ~np.isnan(left_x_avg)
            left_fit_coeffs = np.polyfit(self.y_vals[valid_idx], left_x_avg[valid_idx], 2)
        if right_x_avg is not None and np.count_nonzero(~np.isnan(right_x_avg)) >= MIN_POINTS_TO_ACCEPT:
            valid_idx = ~np.isnan(right_x_avg)
            right_fit_coeffs = np.polyfit(self.y_vals[valid_idx], right_x_avg[valid_idx], 2)

        # Draw lane polygon if both lanes exist
        output = vis.copy()
        if left_fit_coeffs is not None and right_fit_coeffs is not None:
            left_x_draw = eval_poly(left_fit_coeffs, self.y_vals)
            right_x_draw = eval_poly(right_fit_coeffs, self.y_vals)

            # Build polygon points
            pts_left = np.column_stack((left_x_draw, self.y_vals)).astype(np.int32)
            pts_right = np.column_stack((right_x_draw, self.y_vals)).astype(np.int32)
            pts = np.vstack((pts_left, np.flipud(pts_right)))

            # Fill polygon with translucent overlay
            overlay = output.copy()
            cv2.fillPoly(overlay, [pts], (0, 255, 0))
            cv2.addWeighted(overlay, 0.2, output, 0.8, 0, output)

            # Draw lane boundary lines
            cv2.polylines(output, [pts_left], False, (0, 200, 0), 6)
            cv2.polylines(output, [pts_right], False, (0, 200, 0), 6)
        else:
            # If one side missing, draw the existing side for feedback
            if left_fit_coeffs is not None:
                lx = eval_poly(left_fit_coeffs, self.y_vals)
                cv2.polylines(output, [np.column_stack((lx, self.y_vals)).astype(np.int32)], False, (0,200,0), 6)
            if right_fit_coeffs is not None:
                rx = eval_poly(right_fit_coeffs, self.y_vals)
                cv2.polylines(output, [np.column_stack((rx, self.y_vals)).astype(np.int32)], False, (0,200,0), 6)

        # Lane invasion update using lane positions at bottom y (closest to car)
        left_x_bottom = None
        right_x_bottom = None
        if left_fit_coeffs is not None:
            left_x_bottom = eval_poly(left_fit_coeffs, np.array([self.y_vals[0]]))[0]
        if right_fit_coeffs is not None:
            right_x_bottom = eval_poly(right_fit_coeffs, np.array([self.y_vals[0]]))[0]

        # Update invasion tracker & display
        self.invasion_tracker.update(left_x_bottom, right_x_bottom)
        self.invasion_tracker.display_counts(output)

        # Distances
        dist_left, dist_right = calculate_distances_from_center(left_x_bottom, right_x_bottom, self.w)
        if dist_left is not None and dist_right is not None:
            cv2.putText(output, f"Dist Left: {dist_left:.2f} m", (20, 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(output, f"Dist Right: {dist_right:.2f} m", (20, 185),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return output

    def _generate_x_samples_from_points(self, pts):
        """Given many (x,y) points (from Hough), produce x for each y in self.y_vals by interpolation.
           Returns an array sized NUM_SAMPLE_Y with NaN where not available.
        """
        if not pts:
            return None

        pts = np.array(pts)
        xs = pts[:, 0]
        ys = pts[:, 1]

        # Sort by y to help interpolation
        order = np.argsort(ys)
        ys_sorted = ys[order]
        xs_sorted = xs[order]

        # Remove duplicates in y (keep mean x)
        unique_y, indices = np.unique(ys_sorted, return_index=True)
        # If many duplicates, we could aggregate; here for simplicity we allow interpolation anyway

        # If not enough unique points, bail
        if len(unique_y) < 3:
            return None

        # Interpolate x positions at target y positions; out-of-bounds -> set to nan
        x_at_y = np.interp(self.y_vals, ys_sorted, xs_sorted, left=np.nan, right=np.nan)

        # Where interpolation yields NaN because outside y-range, replace with nan
        # (np.interp doesn't produce NaN for outside range, so do bounds check)
        min_y, max_y = ys_sorted.min(), ys_sorted.max()
        out_of_bounds = (self.y_vals < min_y) | (self.y_vals > max_y)
        x_at_y[out_of_bounds] = np.nan

        # If too many NaNs, consider invalid
        if np.count_nonzero(~np.isnan(x_at_y)) < MIN_POINTS_TO_ACCEPT:
            return None

        return x_at_y

# -------------------
# Run video processing
# -------------------
def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("Error opening video file:", VIDEO_PATH)
        return

    ret, frame = cap.read()
    if not ret:
        print("Error reading first frame.")
        return

    detector = LaneDetector(frame.shape)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        processed = detector.process_frame(frame)
        cv2.imshow("Advanced Lane Detection - Smoothed", processed)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        # Optional: press 's' to save a snapshot
        if key == ord('s'):
            cv2.imwrite("lane_snapshot.png", processed)
            print("Saved lane_snapshot.png")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
