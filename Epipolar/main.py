import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
from matplotlib.widgets import Button

# ============ CONFIGURATION ============
LEFT_IMAGE = "house1.jpg"
RIGHT_IMAGE = "house2.jpg"
OUTPUT_DIR = "epipolar_results"
# =======================================

# Create output directory
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# Global variable for clicked point
clicked_point = None
fig = None
ax_left = None
ax_right = None
img_left_display = None
img_right_display = None
F_matrix = None
img_left_gray = None
img_right_gray = None


def load_images():
    """Load left and right images for epipolar geometry"""
    global img_left_gray, img_right_gray

    print("\n" + "=" * 60)
    print("   EPIPOLAR GEOMETRY VISUALIZATION")
    print("   Using house1.jpg and house2.jpg")
    print("=" * 60)

    print("\n📸 Loading images...")

    img_left_gray = cv2.imread(LEFT_IMAGE, 0)
    img_right_gray = cv2.imread(RIGHT_IMAGE, 0)

    if img_left_gray is None:
        print(f"\n❌ ERROR: Cannot find '{LEFT_IMAGE}'")
        return False, False

    if img_right_gray is None:
        print(f"\n❌ ERROR: Cannot find '{RIGHT_IMAGE}'")
        return False, False

    print(f"   ✅ Loaded: {LEFT_IMAGE} ({img_left_gray.shape[1]}x{img_left_gray.shape[0]})")
    print(f"   ✅ Loaded: {RIGHT_IMAGE} ({img_right_gray.shape[1]}x{img_right_gray.shape[0]})")

    return True, True


def detect_and_match_features():
    """Detect SIFT features and match between two images"""
    global img_left_gray, img_right_gray

    print("\n🔍 Detecting and matching features...")

    # Create SIFT detector
    sift = cv2.SIFT_create()

    # Detect keypoints and descriptors
    kp_left, des_left = sift.detectAndCompute(img_left_gray, None)
    kp_right, des_right = sift.detectAndCompute(img_right_gray, None)

    print(f"   Features in left image: {len(kp_left)}")
    print(f"   Features in right image: {len(kp_right)}")

    # Match features using Brute Force Matcher
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    matches = bf.match(des_left, des_right)

    # Sort by distance and keep best matches
    matches = sorted(matches, key=lambda x: x.distance)[:50]

    print(f"   Best matches found: {len(matches)}")

    # Get matched points coordinates
    pts_left = np.float32([kp_left[m.queryIdx].pt for m in matches])
    pts_right = np.float32([kp_right[m.trainIdx].pt for m in matches])

    return pts_left, pts_right, kp_left, kp_right, matches


def compute_fundamental_matrix(pts_left, pts_right):
    """Compute Fundamental Matrix using RANSAC"""
    global F_matrix

    print("\n📐 Computing Fundamental Matrix...")

    F_matrix, mask = cv2.findFundamentalMat(
        pts_left, pts_right,
        cv2.FM_RANSAC,
        ransacReprojThreshold=1.0,
        confidence=0.99
    )

    if F_matrix is not None:
        print(f"   ✅ Fundamental Matrix computed successfully!")
        print(f"   Matrix:\n{F_matrix}")
        return True
    else:
        print(f"   ❌ Failed to compute Fundamental Matrix")
        return False


def draw_epipolar_line(point_left):
    """
    Draw epipolar line in right image corresponding to point in left image
    """
    global F_matrix, img_right_gray

    x, y = point_left

    # Compute epipolar line: l' = F * x
    line = np.dot(F_matrix, np.array([x, y, 1]))
    a, b, c = line

    # Calculate line boundaries
    h, w = img_right_gray.shape

    if abs(b) > 1e-6:
        y1 = int((-c - a * 0) / b)
        y2 = int((-c - a * w) / b)
        x1, x2 = 0, w
    else:
        # Vertical line case
        x1 = int(-c / a) if abs(a) > 1e-6 else 0
        x2 = x1
        y1, y2 = 0, h

    return (x1, y1), (x2, y2)


def on_click(event):
    """Handle mouse click events"""
    global clicked_point, fig, ax_left, ax_right, img_left_display, img_right_display

    if event.inaxes == ax_left:
        x, y = int(event.xdata), int(event.ydata)
        clicked_point = (x, y)

        print(f"\n🖱️  Clicked at: ({x}, {y})")
        print(f"   Drawing epipolar line in right image...")

        # Update display
        update_display(x, y)


def update_display(x, y):
    """Update the display with clicked point and epipolar line"""
    global fig, ax_left, ax_right, img_left_gray, img_right_gray, F_matrix

    # Clear axes
    ax_left.clear()
    ax_right.clear()

    # Show left image with clicked point
    ax_left.imshow(img_left_gray, cmap='gray')
    ax_left.plot(x, y, 'ro', markersize=10, markerfacecolor='red', markeredgecolor='white', markeredgewidth=2)
    ax_left.set_title(f'HOUSE 1 (Left Image) - Clicked at ({x}, {y})', fontsize=12)
    ax_left.axis('off')

    # Draw epipolar line on right image
    pt1, pt2 = draw_epipolar_line((x, y))

    # Create right image display
    ax_right.imshow(img_right_gray, cmap='gray')

    # Draw the epipolar line
    ax_right.plot([pt1[0], pt2[0]], [pt1[1], pt2[1]], 'g-', linewidth=2)
    ax_right.set_title(f'HOUSE 2 (Right Image) - Epipolar Line', fontsize=12)
    ax_right.axis('off')

    # Add text annotation
    ax_right.text(10, 30, 'Epipolar Line', color='green', fontsize=10,
                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    # Refresh display
    fig.canvas.draw()

    print(f"   ✅ Epipolar line drawn")


def reset_display():
    """Reset display to original images"""
    global fig, ax_left, ax_right, img_left_gray, img_right_gray

    ax_left.clear()
    ax_right.clear()

    ax_left.imshow(img_left_gray, cmap='gray')
    ax_left.set_title('HOUSE 1 (Left Image) - Click any point', fontsize=12)
    ax_left.axis('off')

    ax_right.imshow(img_right_gray, cmap='gray')
    ax_right.set_title('HOUSE 2 (Right Image) - Epipolar line will appear', fontsize=12)
    ax_right.axis('off')

    fig.canvas.draw()
    print("\n🔄 Display reset")


def show_feature_matches():
    """Show feature matches between two images"""
    print("\n" + "=" * 60)
    print("   FEATURE MATCHES VISUALIZATION")
    print("=" * 60)

    # Detect and match features
    pts_left, pts_right, kp_left, kp_right, matches = detect_and_match_features()

    # Convert to color for drawing
    img_left_color = cv2.cvtColor(img_left_gray, cv2.COLOR_GRAY2BGR)
    img_right_color = cv2.cvtColor(img_right_gray, cv2.COLOR_GRAY2BGR)

    # Draw matches
    match_img = cv2.drawMatches(
        img_left_color, kp_left,
        img_right_color, kp_right,
        matches[:30], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    # Save result
    output_path = os.path.join(OUTPUT_DIR, "house_feature_matches.jpg")
    cv2.imwrite(output_path, match_img)
    print(f"\n💾 Feature matches saved to: {output_path}")

    # Display using matplotlib
    plt.figure(figsize=(16, 8))
    plt.imshow(cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB))
    plt.title(f'Feature Matches Between House1 and House2 ({len(matches)} best matches)', fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    input("\n✅ Press ENTER to return to main menu...")


def interactive_epipolar_geometry():
    """Main interactive function using matplotlib"""
    global fig, ax_left, ax_right, img_left_gray, img_right_gray, F_matrix

    # Load images
    success_left, success_right = load_images()
    if not success_left or not success_right:
        input("\n❌ Press ENTER to exit...")
        return

    # Detect and match features
    pts_left, pts_right, _, _, matches = detect_and_match_features()

    if len(matches) < 8:
        print("\n❌ Not enough matches found! Need at least 8 matches.")
        input("\nPress ENTER to continue...")
        return

    # Compute Fundamental Matrix
    if not compute_fundamental_matrix(pts_left, pts_right):
        input("\n❌ Press ENTER to continue...")
        return

    # Create figure
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(16, 8))

    # Display images
    ax_left.imshow(img_left_gray, cmap='gray')
    ax_left.set_title('HOUSE 1 (Left Image) - Click any point', fontsize=12)
    ax_left.axis('off')

    ax_right.imshow(img_right_gray, cmap='gray')
    ax_right.set_title('HOUSE 2 (Right Image) - Epipolar line will appear', fontsize=12)
    ax_right.axis('off')

    # Connect click event
    fig.canvas.mpl_connect('button_press_event', on_click)

    # Add instructions
    plt.suptitle('Epipolar Geometry Visualization | Click on LEFT image to see epipolar line on RIGHT image',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    print("\n" + "=" * 60)
    print(" 📖 INSTRUCTIONS")
    print("=" * 60)
    print(" 🖱️  CLICK any point in the LEFT image (House 1)")
    print(" 📍 The corresponding EPIPOLAR LINE appears in the RIGHT image (House 2)")
    print(" 🔴 Red dot shows where you clicked")
    print(" 🟢 Green line is the epipolar line")
    print("\n ⌨️  To exit, close the matplotlib window")
    print("=" * 60)

    plt.show()

    print("\n✅ Interactive session ended")


def save_results():
    """Save epipolar geometry results to files"""
    print("\n" + "=" * 60)
    print("   SAVING EPIPOLAR GEOMETRY RESULTS")
    print("=" * 60)

    success_left, success_right = load_images()
    if not success_left or not success_right:
        return

    # Detect and match features
    pts_left, pts_right, kp_left, kp_right, matches = detect_and_match_features()

    if len(matches) < 8:
        print("❌ Not enough matches to compute Fundamental Matrix")
        return

    # Compute Fundamental Matrix
    if not compute_fundamental_matrix(pts_left, pts_right):
        print("❌ Failed to compute Fundamental Matrix")
        return

    # Save Fundamental Matrix to file
    np.savetxt(os.path.join(OUTPUT_DIR, "fundamental_matrix.txt"), F_matrix)
    print(f"\n💾 Fundamental Matrix saved to: {OUTPUT_DIR}/fundamental_matrix.txt")

    # Save matches info
    with open(os.path.join(OUTPUT_DIR, "matches_info.txt"), 'w') as f:
        f.write("Epipolar Geometry Results\n")
        f.write("=" * 40 + "\n")
        f.write(f"Left image: {LEFT_IMAGE}\n")
        f.write(f"Right image: {RIGHT_IMAGE}\n")
        f.write(f"Total features in left: {len(kp_left)}\n")
        f.write(f"Total features in right: {len(kp_right)}\n")
        f.write(f"Best matches found: {len(matches)}\n")
        f.write(f"\nFundamental Matrix:\n{F_matrix}\n")

    print(f"💾 Matches info saved to: {OUTPUT_DIR}/matches_info.txt")
    print("\n✅ All results saved successfully!")


# ============ MAIN PROGRAM ============
if __name__ == "main":
    while True:
        print("\n" + "=" * 60)
        print("   EPIPOLAR GEOMETRY VISUALIZATION")
        print("   Computer Vision Mini-Project #4")
        print("   Using house1.jpg and house2.jpg")
        print("=" * 60)

        # Check if images exist
        if not os.path.exists(LEFT_IMAGE):
            print(f"\n❌ ERROR: Cannot find '{LEFT_IMAGE}'")
            print(f"\n📁 Please make sure these files are in the current folder:")
            print(f"   - house1.jpg")
            print(f"   - house2.jpg")
            input("\nPress ENTER to exit...")
            break
            if not os.path.exists(RIGHT_IMAGE):
                print(f"\n❌ ERROR: Cannot find '{RIGHT_IMAGE}'")
                print(f"\n📁 Please make sure these files are in the current folder:")
                print(f"   - house1.jpg")
                print(f"   - house2.jpg")
                input("\nPress ENTER to exit...")
                break

            print("\n📋 Choose an option:")
            print("=" * 50)
            print("1. 🔬 Interactive Epipolar Geometry (CLICK on House 1)")
            print("2. 🔗 Show Feature Matches Visualization")
            print("3. 💾 Save Results to Files")
            print("4. 🚪 Exit")
            print("=" * 50)

            choice = input("\n👉 Enter choice (1/2/3/4): ")

            if choice == "1":
                interactive_epipolar_geometry()
            elif choice == "2":
                show_feature_matches()
            elif choice == "3":
                save_results()
                input("\nPress ENTER to continue...")
            elif choice == "4":
                print("\n👋 Exiting program. Goodbye!")
                break
            else:
                print("❌ Invalid choice! Please enter 1, 2, 3, or 4")
