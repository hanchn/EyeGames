import cv2
import mediapipe as mp
import numpy as np
import time
from ursina import *
from PIL import Image
from ursina.prefabs.first_person_controller import FirstPersonController # 用于摄像机控制

# --- 计算机视觉设置 ---
SQUEEZE_THRESHOLD = 0.12 # 判断握拳的阈值 (与之前相同)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands_detector = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
cap = cv2.VideoCapture(0)

# --- 游戏状态和变量 ---
score = 0
game_duration = 60
start_time = time.time()
camera_running = True

# --- 手势处理类 (复用挤奶逻辑) ---
class HandProcessor:
    def __init__(self):
        self.hand_closed_prev = {'Left': False, 'Right': False}

    def is_fist(self, landmarks):
        """检测是否握拳 (复用上一版逻辑)"""
        wrist = landmarks[0]
        fingertips = [8, 12, 16, 20] 
        avg_distance = 0
        for tip_idx in fingertips:
            tip = landmarks[tip_idx]
            dist_sq = (tip.x - wrist.x)**2 + (tip.y - wrist.y)**2
            avg_distance += dist_sq
        avg_distance /= len(fingertips)
        return avg_distance < SQUEEZE_THRESHOLD

    def process(self, frame):
        """处理图像，返回双手中心点和是否触发挤压"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands_detector.process(rgb_frame)
        
        hands_pos = []
        squeeze_triggered = False
        
        if results.multi_hand_landmarks and results.multi_handedness:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                label = results.multi_handedness[idx].classification[0].label
                
                # 1. 挤压检测
                is_currently_closed = self.is_fist(hand_landmarks.landmark)
                if is_currently_closed and not self.hand_closed_prev[label]:
                    squeeze_triggered = True
                self.hand_closed_prev[label] = is_currently_closed

                # 2. 获取手掌中心位置 (归一化坐标)
                palm_x = (hand_landmarks.landmark[0].x + hand_landmarks.landmark[9].x) / 2
                palm_y = (hand_landmarks.landmark[0].y + hand_landmarks.landmark[9].y) / 2
                hands_pos.append((palm_x, palm_y))
                
                # 绘制 CV 骨骼 (可选)
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        return hands_pos, squeeze_triggered, frame

# --- 3D 游戏实体和逻辑 ---

# 定义全局实体
cow = None
bottle = None
score_text = None
time_text = None
hand_processor = HandProcessor()

def build_cow():
    """使用 Ursina 几何体构建简易 3D 奶牛"""
    # 身体 (棕色)
    body = Entity(model='cube', color=color.rgb(139, 69, 19), scale=(4, 2, 2), position=(0, 2, 0))
    # 头部 (白色)
    head = Entity(model='sphere', color=color.white, scale=1.5, position=(-2.5, 3.5, 0))
    # 四肢 (黑色方柱)
    Entity(model='cube', color=color.black, scale=(0.5, 2, 0.5), position=(-1.5, 0, 1))
    Entity(model='cube', color=color.black, scale=(0.5, 2, 0.5), position=(1.5, 0, 1))
    Entity(model='cube', color=color.black, scale=(0.5, 2, 0.5), position=(-1.5, 0, -1))
    Entity(model='cube', color=color.black, scale=(0.5, 2, 0.5), position=(1.5, 0, -1))
    
    # 乳房 (粉色小球 - 挤奶触发区域)
    udders = []
    udders.append(Entity(model='sphere', color=color.pink, scale=0.3, position=(-0.5, 1, 0.5), collider='sphere', name='udder'))
    udders.append(Entity(model='sphere', color=color.pink, scale=0.3, position=(0.5, 1, 0.5), collider='sphere', name='udder'))
    return udders # 返回乳房实体，用于碰撞检测

def update():
    global score, camera_running, start_time
    
    # 游戏时间逻辑
    elapsed = time.time() - start_time
    remaining_time = max(0, game_duration - elapsed)
    time_text.text = f"Time: {int(remaining_time)}s"
    
    if remaining_time == 0:
        time_text.text = "TIME'S UP!"
        # 冻结游戏逻辑
        return 

    # 1. CV 处理
    ret, frame = cap.read()
    if not ret:
        print("Camera error.")
        return
        
    # 镜像和处理
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    hands_pos_norm, squeeze_triggered, processed_frame = hand_processor.process(frame)
    
    # 显示CV画面在屏幕左下角 (使用 Ursina Textures)
    frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
    frame_texture = Texture(Image.fromarray(frame_rgb))
    
    # 使用一个简单的屏幕 Entity 来显示 CV 画面
    global cv_display
    if cv_display:
        cv_display.texture = frame_texture
    
    # 2. 瓶子移动逻辑 (双手控制)
    if len(hands_pos_norm) >= 2:
        # 计算两手中心点在归一化 CV 坐标中的平均值
        avg_x_norm = (hands_pos_norm[0][0] + hands_pos_norm[1][0]) / 2
        avg_y_norm = (hands_pos_norm[0][1] + hands_pos_norm[1][1]) / 2
        
        # 映射归一化坐标到 3D 场景坐标 (X: -4到4, Y: 0.5到4, Z: 0)
        # 归一化 X (0-1) 映射到 3D X (-4 到 4)
        bottle_target_x = lerp(-4, 4, avg_x_norm)
        # 归一化 Y (0-1) 映射到 3D Y (4 到 0.5, Y轴向下为正，需要反转)
        bottle_target_y = lerp(4, 0.5, avg_y_norm)
        
        # 平滑移动瓶子
        bottle.x = lerp(bottle.x, bottle_target_x, time.dt * 10)
        bottle.y = lerp(bottle.y, bottle_target_y, time.dt * 10)
        
        # 3. 挤奶触发逻辑
        if squeeze_triggered:
            # 检测瓶子是否在乳房下方 (即：瓶子是否与乳房碰撞区域重叠)
            if bottle.intersects(cow_udders[0]) or bottle.intersects(cow_udders[1]):
                global score
                score += 1
                score_text.text = f"Milk Score: {score}"
                
                # 增加视觉反馈 (在挤奶位置喷射粒子)
                Audio('click', autoplay=True, loop=False) # 声音反馈
                for _ in range(5):
                    # 简化粒子效果，发射一个小球向上
                    ParticleSystem(position=bottle.position, 
                                   scale=0.1, 
                                   color=color.white, 
                                   duration=0.5, 
                                   speed=1,
                                   entity_to_follow=bottle)

# --- 游戏初始化 ---

# 启动 Ursina
app = Ursina(borderless=False, title='3D Gesture Milking')
from ursina import application
application.base.render.setShaderOff()
application.base.render.setShaderAuto(False)

# 设置摄像机位置 (固定视角)
camera.position = (0, 5, -8)
camera.rotation_x = 15
camera.look_at(Vec3(0, 2, 0))
EditorCamera()

# 创建地面
Entity(model='plane', collider='box', scale=(50, 1, 50), color=color.green)

# 构建奶牛和乳房，并将乳房保存下来用于碰撞检测
cow_udders = build_cow()

# 创建双手控制的牛奶瓶 (圆柱体)
bottle = Entity(model='cube', color=color.light_gray, scale=(0.5, 1.5, 0.5), position=(0, 0.75, 0), collider='box')

# 文本 UI
score_text = Text(text=f"Milk Score: {score}", position=(-.8, .45), scale=2, color=color.black)
time_text = Text(text=f"Time: {game_duration}s", position=(.7, .45), scale=2, color=color.black)

# CV 画面显示 (ScreenPanel 适合 UI)
cv_display = Entity(model='quad', 
                    parent=camera.ui, 
                    position=(-.8, -.4), 
                    scale=(.3, .3 * (480/640)), # 保持宽高比
                    z=-1)

# 启动游戏循环
app.run()

# 清理资源
cap.release()
cv2.destroyAllWindows()