import cv2
import mediapipe as mp
import pygame
import random
import numpy as np
import time

# --- 游戏参数设置 ---
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
PLAYER_SIZE = 50
ENEMY_SIZE = 40
BULLET_SIZE = 5
PLAYER_COLOR = (0, 255, 0)
ENEMY_COLOR = (255, 0, 0)
BULLET_COLOR = (255, 255, 0)
FPS = 60

# --- 核弹与眨眼设置 ---
NUKE_COOLDOWN = 5.0      # 核弹冷却时间 (秒)
BLINK_THRESHOLD = 0.004  # 眨眼阈值 (上下眼睑距离，根据距离摄像头的远近可能需要微调)
BLINK_CONSEC_FRAMES = 1  # 连续多少帧检测到闭眼才触发 (防抖)

# --- MediaPipe 关键点索引 ---
# 左眼: 上眼睑 159, 下眼睑 145
# 右眼: 上眼睑 386, 下眼睑 374
LEFT_EYE_TOP_BOTTOM = [159, 145]
RIGHT_EYE_TOP_BOTTOM = [386, 374]

# --- 初始化 Pygame ---
pygame.init()
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pygame.display.set_caption("眼动战机：眨眼释放核弹 (Blink for Nuke)")
clock = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 24)
big_font = pygame.font.SysFont("Arial", 60, bold=True)

# --- 初始化 MediaPipe ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- 游戏类定义 ---

class Player(pygame.sprite.Sprite):
    def __init__(self):
        super().__init__()
        self.image = pygame.Surface((PLAYER_SIZE, PLAYER_SIZE), pygame.SRCALPHA)
        pygame.draw.polygon(self.image, PLAYER_COLOR, 
                            [(PLAYER_SIZE//2, 0), (0, PLAYER_SIZE), (PLAYER_SIZE, PLAYER_SIZE)])
        self.rect = self.image.get_rect()
        self.rect.center = (SCREEN_WIDTH // 2, SCREEN_HEIGHT - 100)
        self.target_x = self.rect.centerx
        self.target_y = self.rect.centery
        self.smooth_factor = 0.2

    def update(self, eye_x, eye_y):
        if eye_x is not None and eye_y is not None:
            target_screen_x = int(eye_x * SCREEN_WIDTH)
            target_screen_y = int(eye_y * SCREEN_HEIGHT)
            self.rect.centerx += (target_screen_x - self.rect.centerx) * self.smooth_factor
            self.rect.centery += (target_screen_y - self.rect.centery) * self.smooth_factor
        self.rect.clamp_ip(screen.get_rect())

    def shoot(self):
        return Bullet(self.rect.centerx, self.rect.top)

class Enemy(pygame.sprite.Sprite):
    def __init__(self):
        super().__init__()
        self.image = pygame.Surface((ENEMY_SIZE, ENEMY_SIZE))
        self.image.fill(ENEMY_COLOR)
        self.rect = self.image.get_rect()
        self.rect.x = random.randrange(0, SCREEN_WIDTH - ENEMY_SIZE)
        self.rect.y = random.randrange(-100, -40)
        self.speed_y = random.randrange(2, 6)

    def update(self):
        self.rect.y += self.speed_y
        if self.rect.top > SCREEN_HEIGHT:
            self.kill()

class Bullet(pygame.sprite.Sprite):
    def __init__(self, x, y):
        super().__init__()
        self.image = pygame.Surface((BULLET_SIZE, 15))
        self.image.fill(BULLET_COLOR)
        self.rect = self.image.get_rect()
        self.rect.centerx = x
        self.rect.bottom = y
        self.speed_y = -10

    def update(self):
        self.rect.y += self.speed_y
        if self.rect.bottom < 0:
            self.kill()

class NukeEffect(pygame.sprite.Sprite):
    """核弹爆炸的视觉效果"""
    def __init__(self):
        super().__init__()
        self.image = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
        self.image.fill((255, 255, 255)) # 全白
        self.rect = self.image.get_rect()
        self.alpha = 255 # 透明度
        
    def update(self):
        self.alpha -= 15 # 逐渐消失
        if self.alpha <= 0:
            self.kill()
        else:
            self.image.set_alpha(self.alpha)

# --- 辅助函数 ---

def get_iris_position(frame_w, frame_h, landmarks):
    """获取虹膜中心"""
    left_iris = landmarks[468]
    right_iris = landmarks[473]
    center_x = (left_iris.x + right_iris.x) / 2
    center_y = (left_iris.y + right_iris.y) / 2
    return center_x, center_y

def is_blinking(landmarks):
    """检测是否眨眼 (计算上下眼睑的垂直距离)"""
    # 获取左眼上下点
    l_top = landmarks[LEFT_EYE_TOP_BOTTOM[0]]
    l_bot = landmarks[LEFT_EYE_TOP_BOTTOM[1]]
    # 获取右眼上下点
    r_top = landmarks[RIGHT_EYE_TOP_BOTTOM[0]]
    r_bot = landmarks[RIGHT_EYE_TOP_BOTTOM[1]]

    # 计算距离 (注意 y 轴向下增加)
    l_dist = abs(l_top.y - l_bot.y)
    r_dist = abs(r_top.y - r_bot.y)
    
    # 取平均值
    avg_dist = (l_dist + r_dist) / 2.0
    
    # 如果距离小于阈值，认为是闭眼
    return avg_dist < BLINK_THRESHOLD, avg_dist

# --- 主程序 ---
def main():
    cap = cv2.VideoCapture(0)
    camera_available = cap.isOpened()
    
    all_sprites = pygame.sprite.Group()
    enemies = pygame.sprite.Group()
    bullets = pygame.sprite.Group()
    effects = pygame.sprite.Group()
    
    player = Player()
    all_sprites.add(player)
    
    score = 0
    running = True
    
    # 核弹状态
    last_nuke_time = 0
    blink_counter = 0 # 用于防抖
    
    SENSITIVITY_MARGIN = 0.2 

    while running:
        current_time = time.time()
        
        # 1. Pygame 事件
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

        eye_norm_x, eye_norm_y = None, None
        blink_detected = False
        eye_dist_debug = 0
        frame = None

        if camera_available:
            ret, frame_cam = cap.read()
            if not ret:
                camera_available = False
            else:
                frame = cv2.flip(frame_cam, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, _ = frame.shape
                results = face_mesh.process(rgb_frame)
                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        raw_x, raw_y = get_iris_position(w, h, face_landmarks.landmark)
                        eye_norm_x = np.interp(raw_x, [0.5 - SENSITIVITY_MARGIN, 0.5 + SENSITIVITY_MARGIN], [0, 1])
                        eye_norm_y = np.interp(raw_y, [0.5 - SENSITIVITY_MARGIN, 0.5 + SENSITIVITY_MARGIN], [0, 1])
                        is_closed, eye_dist_debug = is_blinking(face_landmarks.landmark)
                        if is_closed:
                            blink_counter += 1
                        else:
                            blink_counter = 0
                        if blink_counter >= BLINK_CONSEC_FRAMES:
                            blink_detected = True
                        cx, cy = int(raw_x * w), int(raw_y * h)
                        color = (0, 0, 255) if blink_detected else (0, 255, 0)
                        cv2.circle(frame, (cx, cy), 5, color, -1)
        else:
            mx, my = pygame.mouse.get_pos()
            eye_norm_x = mx / SCREEN_WIDTH
            eye_norm_y = my / SCREEN_HEIGHT

        # 3. 触发核弹逻辑
        time_since_nuke = current_time - last_nuke_time
        if blink_detected and time_since_nuke > NUKE_COOLDOWN:
            # 触发核弹！
            last_nuke_time = current_time
            score += len(enemies) * 10 # 奖励分数
            enemies.empty() # 清除所有敌人
            all_sprites.empty()
            all_sprites.add(player) # 重新添加玩家
            
            # 添加特效
            effect = NukeEffect()
            all_sprites.add(effect)
            effects.add(effect)
            print("NUKE FIRED!")

        # 4. 游戏更新
        player.update(eye_norm_x, eye_norm_y)
        
        # 生成敌人
        if len(enemies) < 6 and random.randint(0, 100) < 3:
            e = Enemy()
            all_sprites.add(e)
            enemies.add(e)
            
        # 自动射击
        if random.randint(0, 10) == 0:
            b = player.shoot()
            all_sprites.add(b)
            bullets.add(b)
            
        enemies.update()
        bullets.update()
        effects.update()

        # 碰撞检测
        hits = pygame.sprite.groupcollide(enemies, bullets, True, True)
        for hit in hits:
            score += 10
            
        if pygame.sprite.spritecollide(player, enemies, False):
            print("Game Over! Score:", score)
            # 简单重启逻辑
            enemies.empty()
            bullets.empty()
            score = 0
            time.sleep(1)

        # 5. 渲染
        screen.fill((30, 30, 30))
        all_sprites.draw(screen) # 这里会画出 NukeEffect (全屏白光)
        
        # UI: 分数
        score_text = font.render(f"Score: {score}", True, (255, 255, 255))
        screen.blit(score_text, (10, 10))
        
        # UI: 核弹冷却条
        bar_width = 200
        bar_height = 20
        fill_ratio = min(time_since_nuke / NUKE_COOLDOWN, 1.0)
        bar_color = (0, 255, 255) if fill_ratio >= 1.0 else (100, 100, 100)
        
        pygame.draw.rect(screen, (50, 50, 50), (10, 50, bar_width, bar_height)) # 底槽
        pygame.draw.rect(screen, bar_color, (10, 50, bar_width * fill_ratio, bar_height)) # 进度
        pygame.draw.rect(screen, (255, 255, 255), (10, 50, bar_width, bar_height), 2) # 边框
        
        nuke_text = font.render("NUKE READY (BLINK!)" if fill_ratio >= 1.0 else "CHARGING...", True, bar_color)
        screen.blit(nuke_text, (10, 75))

        if frame is not None:
            cv2.putText(frame, f"Dist: {eye_dist_debug:.4f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            frame_surface = pygame.surfarray.make_surface(cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE))
            frame_surface = pygame.transform.scale(frame_surface, (160, 120))
            screen.blit(frame_surface, (SCREEN_WIDTH - 170, SCREEN_HEIGHT - 130))
            pygame.draw.rect(screen, (255, 255, 255), (SCREEN_WIDTH - 170, SCREEN_HEIGHT - 130, 160, 120), 2)

        pygame.display.flip()
        clock.tick(FPS)

    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()

if __name__ == "__main__":
    main()