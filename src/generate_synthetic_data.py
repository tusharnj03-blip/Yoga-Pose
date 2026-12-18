import os
import cv2
import numpy as np
import random

def create_blank_image(width=300, height=300, bg_color=None):
    if bg_color is None:
        # Create a nice soft background gradient or solid color
        bg_color = (random.randint(220, 255), random.randint(220, 255), random.randint(220, 255))
    image = np.ones((height, width, 3), dtype=np.uint8)
    image[:] = bg_color
    return image

def draw_pose(image, head, torso_start, torso_end, l_arm_joints, r_arm_joints, l_leg_joints, r_leg_joints):
    color = (50, 50, 50)
    # Draw head
    cv2.circle(image, head, 18, color, -1)
    
    # Draw torso
    cv2.line(image, torso_start, torso_end, color, 8)
    
    # Draw left arm
    prev = torso_start
    for joint in l_arm_joints:
        cv2.line(image, prev, joint, color, 6)
        prev = joint
        
    # Draw right arm
    prev = torso_start
    for joint in r_arm_joints:
        cv2.line(image, prev, joint, color, 6)
        prev = joint
        
    # Draw left leg
    prev = torso_end
    for joint in l_leg_joints:
        cv2.line(image, prev, joint, color, 6)
        prev = joint
        
    # Draw right leg
    prev = torso_end
    for joint in r_leg_joints:
        cv2.line(image, prev, joint, color, 6)
        prev = joint

def generate_tree_pose(image_idx, noise_scale=5):
    # Tree Pose: Standing straight, one leg bent (forming triangle), hands raised above head or in prayer
    img = create_blank_image()
    h, w, _ = img.shape
    cx, cy = w // 2, h // 2
    
    # Add noise to joint positions to simulate real human variation
    def jitter(pt):
        return (pt[0] + random.randint(-noise_scale, noise_scale), 
                pt[1] + random.randint(-noise_scale, noise_scale))
    
    head = jitter((cx, 60))
    torso_start = jitter((cx, 75))
    torso_end = jitter((cx, 160))
    
    # Hands raised above head
    l_shoulder = torso_start
    l_elbow = jitter((cx - 30, 45))
    l_wrist = jitter((cx - 15, 20))
    
    r_shoulder = torso_start
    r_elbow = jitter((cx + 30, 45))
    r_wrist = jitter((cx + 15, 20))
    
    # Standing leg (left leg straight down)
    l_hip = torso_end
    l_knee = jitter((cx - 10, 220))
    l_ankle = jitter((cx - 10, 280))
    
    # Bent leg (right leg foot resting on left knee)
    r_hip = torso_end
    r_knee = jitter((cx + 40, 190))
    r_ankle = jitter((cx - 10, 220)) # Rest on left knee
    
    draw_pose(img, head, torso_start, torso_end, 
              [l_elbow, l_wrist], [r_elbow, r_wrist],
              [l_knee, l_ankle], [r_knee, r_ankle])
    return img

def generate_warrior_pose(image_idx, noise_scale=5):
    # Warrior Pose: Wide stance, arms extended horizontally, head turned
    img = create_blank_image()
    h, w, _ = img.shape
    cx, cy = w // 2, h // 2
    
    def jitter(pt):
        return (pt[0] + random.randint(-noise_scale, noise_scale), 
                pt[1] + random.randint(-noise_scale, noise_scale))
        
    head = jitter((cx, 80))
    torso_start = jitter((cx, 95))
    torso_end = jitter((cx, 170))
    
    # Arms horizontal
    l_elbow = jitter((cx - 50, 95))
    l_wrist = jitter((cx - 100, 95))
    
    r_elbow = jitter((cx + 50, 95))
    r_wrist = jitter((cx + 100, 95))
    
    # Wide legs (left leg bent forward, right leg straight back)
    l_knee = jitter((cx - 40, 220))
    l_ankle = jitter((cx - 70, 270))
    
    r_knee = jitter((cx + 45, 210))
    r_ankle = jitter((cx + 80, 270))
    
    draw_pose(img, head, torso_start, torso_end,
              [l_elbow, l_wrist], [r_elbow, r_wrist],
              [l_knee, l_ankle], [r_knee, r_ankle])
    return img

def generate_downdog_pose(image_idx, noise_scale=5):
    # Downdog Pose: Inverted V, hips high, head down, hands and feet on ground
    img = create_blank_image()
    h, w, _ = img.shape
    cx, cy = w // 2, h // 2
    
    def jitter(pt):
        return (pt[0] + random.randint(-noise_scale, noise_scale), 
                pt[1] + random.randint(-noise_scale, noise_scale))
    
    # Hips are the highest point of the body (torso_end)
    hips = jitter((cx, 90))
    shoulders = jitter((cx - 50, 160))
    head = jitter((cx - 65, 175))
    
    # Arms going down to ground from shoulders
    l_elbow = jitter((cx - 80, 200))
    l_wrist = jitter((cx - 100, 250))
    
    r_elbow = jitter((cx - 75, 205))
    r_wrist = jitter((cx - 95, 250))
    
    # Legs going down to ground from hips
    l_knee = jitter((cx + 40, 170))
    l_ankle = jitter((cx + 80, 250))
    
    r_knee = jitter((cx + 45, 175))
    r_ankle = jitter((cx + 85, 250))
    
    # Adjust for drawing order (torso is from shoulders to hips)
    draw_pose(img, head, shoulders, hips,
              [l_elbow, l_wrist], [r_elbow, r_wrist],
              [l_knee, l_ankle], [r_knee, r_ankle])
    return img

def generate_cobra_pose(image_idx, noise_scale=5):
    # Cobra Pose: Lying prone, upper body raised, arms pushing up, legs flat
    img = create_blank_image()
    h, w, _ = img.shape
    cx, cy = w // 2, h // 2

    def jitter(pt):
        return (pt[0] + random.randint(-noise_scale, noise_scale),
                pt[1] + random.randint(-noise_scale, noise_scale))

    head = jitter((cx - 20, 140))
    torso_start = jitter((cx - 10, 170))   # shoulders (raised)
    torso_end   = jitter((cx + 60, 220))   # hips (on ground)

    # Arms pushing down to ground
    l_elbow = jitter((cx - 20, 195))
    l_wrist = jitter((cx - 30, 225))
    r_elbow = jitter((cx - 20, 195))
    r_wrist = jitter((cx - 30, 225))

    # Legs flat on ground, together
    l_knee  = jitter((cx + 100, 225))
    l_ankle = jitter((cx + 140, 225))
    r_knee  = jitter((cx + 100, 225))
    r_ankle = jitter((cx + 140, 225))

    draw_pose(img, head, torso_start, torso_end,
              [l_elbow, l_wrist], [r_elbow, r_wrist],
              [l_knee, l_ankle], [r_knee, r_ankle])
    return img


def generate_chair_pose(image_idx, noise_scale=5):
    # Chair Pose: Knees bent as if sitting, arms raised overhead
    img = create_blank_image()
    h, w, _ = img.shape
    cx, cy = w // 2, h // 2

    def jitter(pt):
        return (pt[0] + random.randint(-noise_scale, noise_scale),
                pt[1] + random.randint(-noise_scale, noise_scale))

    head = jitter((cx, 60))
    torso_start = jitter((cx, 80))
    torso_end   = jitter((cx, 170))

    # Arms raised overhead, slightly forward
    l_elbow = jitter((cx - 20, 50))
    l_wrist = jitter((cx - 25, 20))
    r_elbow = jitter((cx + 20, 50))
    r_wrist = jitter((cx + 25, 20))

    # Bent knees (sitting position) — knees forward, hips back
    l_knee  = jitter((cx - 20, 220))
    l_ankle = jitter((cx - 10, 270))
    r_knee  = jitter((cx + 20, 220))
    r_ankle = jitter((cx + 10, 270))

    draw_pose(img, head, torso_start, torso_end,
              [l_elbow, l_wrist], [r_elbow, r_wrist],
              [l_knee, l_ankle], [r_knee, r_ankle])
    return img


def generate_triangle_pose(image_idx, noise_scale=5):
    # Triangle Pose: Wide stance, torso tilted sideways, one arm down / one up
    img = create_blank_image()
    h, w, _ = img.shape
    cx, cy = w // 2, h // 2

    def jitter(pt):
        return (pt[0] + random.randint(-noise_scale, noise_scale),
                pt[1] + random.randint(-noise_scale, noise_scale))

    head = jitter((cx - 10, 110))
    torso_start = jitter((cx, 130))   # shoulders (tilted)
    torso_end   = jitter((cx + 10, 200))  # hips

    # Left arm reaching down toward left ankle
    l_elbow = jitter((cx - 40, 170))
    l_wrist = jitter((cx - 70, 230))

    # Right arm raised straight up
    r_elbow = jitter((cx + 30, 95))
    r_wrist = jitter((cx + 35, 60))

    # Wide leg stance
    l_knee  = jitter((cx - 50, 240))
    l_ankle = jitter((cx - 80, 280))
    r_knee  = jitter((cx + 50, 230))
    r_ankle = jitter((cx + 85, 278))

    draw_pose(img, head, torso_start, torso_end,
              [l_elbow, l_wrist], [r_elbow, r_wrist],
              [l_knee, l_ankle], [r_knee, r_ankle])
    return img



def generate_mountain_pose(image_idx, noise_scale=5):
    # Mountain Pose: Standing straight, feet close together, arms hanging at the sides
    img = create_blank_image()
    h, w, _ = img.shape
    cx, cy = w // 2, h // 2
    
    def jitter(pt):
        return (pt[0] + random.randint(-noise_scale, noise_scale), 
                pt[1] + random.randint(-noise_scale, noise_scale))
    
    head = jitter((cx, 60))
    torso_start = jitter((cx, 75))
    torso_end = jitter((cx, 160))
    
    # Arms hanging straight down, close to torso
    l_elbow = jitter((cx - 15, 115))
    l_wrist = jitter((cx - 15, 155))
    
    r_elbow = jitter((cx + 15, 115))
    r_wrist = jitter((cx + 15, 155))
    
    # Narrow leg stance, straight down
    l_knee = jitter((cx - 10, 220))
    l_ankle = jitter((cx - 10, 280))
    
    r_knee = jitter((cx + 10, 220))
    r_ankle = jitter((cx + 10, 280))
    
    draw_pose(img, head, torso_start, torso_end,
              [l_elbow, l_wrist], [r_elbow, r_wrist],
              [l_knee, l_ankle], [r_knee, r_ankle])
    return img


def generate_plank_pose(image_idx, noise_scale=5):
    # Plank Pose: Horizontal body support on wrists and toes.
    img = create_blank_image()
    h, w, _ = img.shape
    cx, cy = w // 2, h // 2
    
    def jitter(pt):
        return (pt[0] + random.randint(-noise_scale, noise_scale), 
                pt[1] + random.randint(-noise_scale, noise_scale))
                
    head = jitter((cx - 85, 135))
    torso_start = jitter((cx - 60, 155)) # shoulders
    torso_end = jitter((cx + 20, 165))   # hips
    
    # Supporting arms going straight down
    l_elbow = jitter((cx - 60, 195))
    l_wrist = jitter((cx - 60, 235))
    
    r_elbow = jitter((cx - 55, 195))
    r_wrist = jitter((cx - 55, 235))
    
    # Legs extending backwards to the ground
    l_knee = jitter((cx + 60, 200))
    l_ankle = jitter((cx + 100, 235))
    
    r_knee = jitter((cx + 65, 205))
    r_ankle = jitter((cx + 105, 235))
    
    draw_pose(img, head, torso_start, torso_end,
              [l_elbow, l_wrist], [r_elbow, r_wrist],
              [l_knee, l_ankle], [r_knee, r_ankle])
    return img


def generate_seated_forward_bend_pose(image_idx, noise_scale=5):
    # Seated Forward Bend: Sitting on ground, legs extended horizontally forward, torso folded forward, hands touching feet.
    img = create_blank_image()
    h, w, _ = img.shape
    cx, cy = w // 2, h // 2
    
    def jitter(pt):
        return (pt[0] + random.randint(-noise_scale, noise_scale), 
                pt[1] + random.randint(-noise_scale, noise_scale))
                
    torso_end = jitter((cx - 40, 220))   # Hips/sitting base
    torso_start = jitter((cx, 190))      # Shoulders/upper torso folded forward
    head = jitter((cx + 15, 175))        # Head folded forward/down
    
    # Straight legs extending forward horizontally on ground
    l_knee = jitter((cx + 10, 220))
    l_ankle = jitter((cx + 60, 220))
    
    r_knee = jitter((cx + 10, 220))
    r_ankle = jitter((cx + 60, 220))
    
    # Arms reaching forward towards feet/ankles
    l_elbow = jitter((cx + 25, 200))
    l_wrist = jitter((cx + 55, 215))
    
    r_elbow = jitter((cx + 25, 200))
    r_wrist = jitter((cx + 55, 215))
    
    draw_pose(img, head, torso_start, torso_end,
              [l_elbow, l_wrist], [r_elbow, r_wrist],
              [l_knee, l_ankle], [r_knee, r_ankle])
    return img


def main():
    base_dir = "data/raw"
    poses = {
        "tree":     generate_tree_pose,
        "warrior":  generate_warrior_pose,
        "downdog":  generate_downdog_pose,
        "cobra":    generate_cobra_pose,
        "chair":    generate_chair_pose,
        "triangle": generate_triangle_pose,
        "mountain": generate_mountain_pose,
        "plank":    generate_plank_pose,
        "seated_forward_bend": generate_seated_forward_bend_pose,
    }

    num_images = 35  # 35 images per pose

    print("Generating synthetic yoga pose images...")
    for pose_name, generator in poses.items():
        pose_dir = os.path.join(base_dir, pose_name)
        os.makedirs(pose_dir, exist_ok=True)

        for idx in range(num_images):
            img = generator(idx)
            file_path = os.path.join(pose_dir, f"{pose_name}_{idx:03d}.jpg")
            cv2.imwrite(file_path, img)

        print(f"Generated {num_images} images for '{pose_name}' pose in {pose_dir}")

    print("Synthetic dataset generation complete!")

if __name__ == "__main__":
    main()

