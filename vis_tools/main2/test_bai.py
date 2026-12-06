import pygame
import math
import random
from moviepy.editor import ImageSequenceClip
import os
import numpy as np

pygame.init()

# 配置（高清水晶质感）
WIDTH, HEIGHT = 1080, 1920
FPS = 30
VIDEO_DURATION = 10  # 慢节奏，凸显水晶通透感
VIDEO_FPS = 30
OUTPUT_VIDEO = "crystal_heart.mp4"

# 水晶色系（通透冷粉，高级不艳俗）
BACKGROUND = (253, 254, 255)  # 极浅背景
CRYSTAL_CORE = (255, 100, 150)  # 水晶核心色
CRYSTAL_REFLECT = (255, 180, 210)  # 反射光
CRYSTAL_GLOW = (240, 220, 230)  # 水晶光晕
LIGHT_SPARKLE = (255, 255, 255)  # 高光亮点

screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.HWSURFACE | pygame.DOUBLEBUF)
pygame.display.set_caption("水晶质感爱心")
clock = pygame.time.Clock()

frames = []
max_frames = VIDEO_DURATION * VIDEO_FPS
frame_count = 0

# 水晶粒子类（通透感+反射高光）
class CrystalParticle:
    def __init__(self, target_x, target_y):
        self.x = WIDTH // 2 + random.randint(-20, 20)
        self.y = HEIGHT // 2 + 100 + random.randint(-20, 20)
        self.target_x = target_x
        self.target_y = target_y
        self.speed = random.uniform(1.2, 2.5)  # 慢速度，凸显水晶厚重感
        self.size = random.uniform(2.0, 3.5)
        self.alpha = 0
        self.glow_radius = 0
        self.sparkle = random.random() < 0.1  # 10%粒子带高光，模拟水晶折射
        self.reached = False

    def update(self, progress):
        if progress > self.activate_time:
            # 渐显（水晶通透感需要缓慢过渡）
            self.alpha = min(240, self.alpha + 3)
            self.glow_radius = min(8, self.glow_radius + 0.07)
            
            # 缓动移动
            dx = self.target_x - self.x
            dy = self.target_y - self.y
            distance = math.hypot(dx, dy)
            if distance > 2:
                speed = self.speed * (distance / 150)  # 距离越近越慢
                self.x += (dx / distance) * speed
                self.y += (dy / distance) * speed
            else:
                self.reached = True
                # 到达后增强高光
                self.glow_radius = min(10, self.glow_radius + 0.05)

    def draw(self, surface):
        if self.alpha > 0:
            # 外层柔光（水晶通透光晕）
            glow_s = pygame.Surface((int(self.size*2 + self.glow_radius*2), int(self.size*2 + self.glow_radius*2)), pygame.SRCALPHA)
            pygame.draw.circle(glow_s, (*CRYSTAL_GLOW, int(self.alpha*0.2)), 
                             (int(self.size + self.glow_radius), int(self.size + self.glow_radius)), 
                             int(self.size + self.glow_radius))
            surface.blit(glow_s, (self.x - self.size - self.glow_radius, self.y - self.size - self.glow_radius))
            
            # 水晶主体（半透明，通透感）
            crystal_s = pygame.Surface((int(self.size*2), int(self.size*2)), pygame.SRCALPHA)
            # 主体色+半透明，模拟水晶质感
            pygame.draw.circle(crystal_s, (*CRYSTAL_REFLECT, int(self.alpha*0.7)), (int(self.size), int(self.size)), int(self.size))
            surface.blit(crystal_s, (self.x - self.size, self.y - self.size))
            
            # 水晶核心（增强轮廓）
            core_s = pygame.Surface((int(self.size*1.5), int(self.size*1.5)), pygame.SRCALPHA)
            pygame.draw.circle(core_s, (*CRYSTAL_CORE, int(self.alpha)), (int(self.size*0.75), int(self.size*0.75)), int(self.size*0.75))
            surface.blit(core_s, (self.x - self.size*0.75, self.y - self.size*0.75))
            
            # 高光亮点（模拟水晶折射）
            if self.sparkle and self.reached:
                sparkle_s = pygame.Surface((int(self.size*0.8), int(self.size*0.8)), pygame.SRCALPHA)
                pygame.draw.circle(sparkle_s, (*LIGHT_SPARKLE, int(self.alpha*0.9)), (int(self.size*0.4), int(self.size*0.4)), int(self.size*0.4))
                surface.blit(sparkle_s, (self.x - self.size*0.2, self.y - self.size*0.2))

# 生成水晶爱心目标点（均匀分布，避免密度不均）
def generate_heart_targets(scale=24, center_x=WIDTH//2, center_y=HEIGHT//2 + 180):
    targets = []
    # 边缘均匀点（水晶轮廓顺滑）
    for t in range(0, 360, 1):
        theta = math.radians(t)
        x = 16 * pow(math.sin(theta), 3)
        y = 13 * math.cos(theta) - 5 * math.cos(2*theta) - 2 * math.cos(3*theta) - math.cos(4*theta)
        targets.append((x * scale + center_x, -y * scale + center_y))
    # 内部均匀填充（按环形分布，避免扎堆）
    for ring in range(3, scale, 2):
        ring_scale = ring / scale
        for t in range(0, 360, 2):
            theta = math.radians(t)
            x = 16 * pow(math.sin(theta), 3) * ring_scale
            y = (13 * math.cos(theta) - 5 * math.cos(2*theta) - 2 * math.cos(3*theta) - math.cos(4*theta)) * ring_scale
            targets.append((x * scale + center_x, -y * scale + center_y))
    # 去重并排序，确保填充均匀
    unique_targets = sorted(list(set(targets)), key=lambda p: math.hypot(p[0]-center_x, p[1]-center_y))
    return unique_targets

# 初始化粒子（按环形激活，更有秩序）
heart_targets = generate_heart_targets()
particles = []
total_particles = len(heart_targets)
# 按距离中心的远近分批激活（从内到外，或从外到内）
for i, (tx, ty) in enumerate(heart_targets):
    p = CrystalParticle(tx, ty)
    # 从内到外激活，模拟水晶凝结过程
    distance = math.hypot(tx - WIDTH//2, ty - (HEIGHT//2 + 180))
    p.activate_time = (distance / 300) * 0.6  # 300是最大距离，按比例激活
    particles.append(p)

# 水晶背景光点（增强氛围）
background_sparkles = []
for _ in range(30):
    x = random.randint(0, WIDTH)
    y = random.randint(0, HEIGHT)
    size = random.uniform(0.5, 1.2)
    alpha = random.randint(20, 60)
    background_sparkles.append((x, y, size, alpha))

# 主循环
running = True
recording = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False

    screen.fill(BACKGROUND)

    # 绘制背景光点
    for x, y, size, alpha in background_sparkles:
        bg_s = pygame.Surface((int(size*2 + 3), int(size*2 + 3)), pygame.SRCALPHA)
        pygame.draw.circle(bg_s, (*LIGHT_SPARKLE, alpha), (int(size + 1.5), int(size + 1.5)), int(size + 1.5))
        screen.blit(bg_s, (x - size - 1.5, y - size - 1.5))

    progress = frame_count / max_frames

    # 更新绘制粒子
    all_reached = True
    reached_count = 0
    for p in particles:
        p.update(progress)
        p.draw(screen)
        if not p.reached:
            all_reached = False
        else:
            reached_count += 1

    # 最终水晶爱心强化（通透感+立体光影）
    if all_reached or progress > 0.75:
        # 1. 核心填充（通透感）
        crystal_core = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        pygame.draw.polygon(crystal_core, (*CRYSTAL_REFLECT, 40), heart_targets)
        screen.blit(crystal_core, (0, 0))
        
        # 2. 边缘高光（水晶轮廓）
        edge_points = [p for p in heart_targets if math.hypot(p[0]-WIDTH//2, p[1]-(HEIGHT//2+180)) > 200]
        crystal_edge = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        pygame.draw.lines(crystal_edge, (*CRYSTAL_CORE, 80), False, edge_points, 2)
        screen.blit(crystal_edge, (0, 0))
        
        # 3. 外层柔光（提升通透感）
        expanded_targets = generate_heart_targets(scale=25, center_x=WIDTH//2, center_y=HEIGHT//2 + 180)
        crystal_glow = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        pygame.draw.polygon(crystal_glow, (*CRYSTAL_GLOW, 25), expanded_targets)
        screen.blit(crystal_glow, (0, 0))

    # 录制高清视频
    if recording and frame_count < max_frames:
        frame = pygame.surfarray.array3d(screen)
        frame = frame.transpose(1, 0, 2)
        frames.append(frame.astype(np.uint8))
        frame_count += 1
        if frame_count % (max_frames//10) == 0:
            print(f"进度：{frame_count/max_frames*100:.0f}% | 已到位粒子：{reached_count/total_particles*100:.0f}%")
    elif frame_count >= max_frames and recording:
        recording = False
        print("生成水晶质感视频中...")
        clip = ImageSequenceClip(frames, fps=VIDEO_FPS)
        clip.write_videofile(
            OUTPUT_VIDEO,
            codec="libx264",
            audio=False,
            preset="slow",
            ffmpeg_params=["-crf", "17"]  # 更低CRF，更高画质
        )
        print(f"水晶爱心视频已保存：{os.path.abspath(OUTPUT_VIDEO)}")

    pygame.display.flip()
    clock.tick(FPS)

pygame.quit()