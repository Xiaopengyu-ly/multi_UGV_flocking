import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import route_planning as rtplan
from matplotlib.animation import FuncAnimation
import kalman_filter as Kalman
import motive_follow as mflw
import path_fitting as pfit
from matplotlib import rcParams
import time
# 设置全局字体为Arial
rcParams['font.family'] = 'simsun'
# 可选：进一步细化字体设置，例如设置字体大小
rcParams['font.size'] = 10
# [187, 187, 187, 187, 187, 187, 185, 185, 185, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 169, 169, 169, 169, 169, 169, 169, 169, 169, 169, 169, 169, 169, 169, 169, 169, 169]
def target_motion(t):
    # 这里是一个例子：x 方向的多项式运动模型
    tx = 17+6*np.sin(0.1*t)
    # 生成一个多项式运动模型的 y 方向数据
    ty = 17+8*np.cos(0.1*t)
    return np.array([tx, ty])

best_population = np.array([[25,  1],
 [ 9,  4],
 [14,  4],
 [ 9, 15],
 [17, 25],
 [10, 21],
 [ 4, 24],
 [ 4, 19],
 [21,  9],
 [22, 14],
 [19,  4],
 [ 4, 14],
 [ 4,  9],
 [ 4,  4],
 [15, 10],
 [15, 17],
 [23, 25],
 [23, 20]])

grid_map = np.zeros([30,30])
obstacles = [(10, 10), (15, 20),(20,20), (25, 20),(12,24),(25,23),(14,15),(16,13)]
for obs in obstacles:
    grid_map[obs[0]][obs[1]]=1
obs_Inf_range = 10
infMap = rtplan.influence_Map(obstacles,obs_Inf_range)
path = []
num_points_path = 0
for j in range(len(best_population)-1):
    goal_a = best_population[j]
    goal_b = best_population[j+1]
    path1,cost = rtplan.a_star_algorithm(goal_a , goal_b ,obstacles,infMap)
    fited_path1, num_points_on_curve = pfit.fit_all_path(path1)
    path+=fited_path1[:]
    num_points_path += num_points_on_curve
# for i in range(num_points_path-1):
#     plt.plot([path[i][0], path[i + 1][0]], [path[i][1], path[i + 1][1]], color='green',linewidth=1.5)
#     # for i in range(len(path1) - 1):
#     #     plt.plot([path1[i][0], path1[i + 1][0]], [path1[i][1], path1[i + 1][1]], color='green')     
# plt.imshow(grid_map.T, cmap="gray_r", vmin=0, vmax=1)
# plt.show()


# Define parameters
# car_pos = np.array([20, 15])
car_pos = np.array([path[0][0], path[0][1]])
iter = 0
target_pos = target_motion(14)  # Initial target position
radar_range = 6  # Maximum radar detection range
radar_angle = np.radians(360)  # Radar field of view angle
epsilon = 0.6  # Distance threshold to consider obstacle
obs_Inf_range = 10
num_radar_samples = 15  # Number of radar samples
# Create an empty map grid and draw static obstacles
# map_grid = np.zeros(map_size)
 # Example obstacle positions
obstacle_coords = [np.array(obstacle) for obstacle in obstacles]
infMap = rtplan.influence_Map(obstacles,obs_Inf_range)
angle_min = -radar_angle / 2
angle_max = radar_angle / 2
angles = np.linspace(angle_min, angle_max, num=num_radar_samples)
mem_target = []
true_pos = []
memory_path = []
iter0 = []
broadcast_target_pos = []
# path = rtplan.a_star_algorithm(car_pos, target_pos, obstacles, infMap)
frames_car = []
frames_target = []
Is_patrol = True
# frames_car[1] = frames_car[1]
# Create distance subplot
fig,ax = plt.subplots()
# ax.set_title("Patrol and Tracking")
ax.set_xlim(0, 30)
ax.set_ylim(0, 30)
ax.set_aspect('equal', adjustable='box')
ax.set_xlabel('X坐标')
ax.set_ylabel('Y坐标')
# for frame in range(11):
def update(frame):
    global car_pos,target_pos,mem_target,iter,broadcast_target_pos,memory_path,Is_patrol,iter0
    target_pos = target_motion(frame)
    ax.cla()
    ax.plot(target_pos[0], target_pos[1], 'go', markersize=5)
    car_pos,cost,memory_path,mem_target,broadcast_target_pos,iter0 = mflw.UGV_swarm_follow(car_pos,target_pos,mem_target,obstacle_coords,angles,radar_range,num_radar_samples,infMap,memory_path,ax,iter0)
    print(Is_patrol)
    if cost == 998:
        if Is_patrol == True:
            iter = iter + 4
            if iter < len(path):
                car_pos = np.array([path[iter][0], path[iter][1]])
        elif Is_patrol == True and not mem_target == []:
            Is_patrol = False
            # if not mem_target == []:
            #     ax.plot(mem_target[0], mem_target[1], 'bo', markersize=8)
            mem_target = broadcast_target_pos
            car_pos,cost,memory_path,mem_target,broadcast_target_pos = mflw.UGV_distant_follow(car_pos,target_pos,mem_target,obstacle_coords,angles,radar_range,num_radar_samples,infMap,memory_path,ax)
    elif cost<700:
        Is_patrol = False
    frames_car.append(car_pos)
    frames_target.append(target_pos)
    if np.linalg.norm(car_pos - target_pos) <= 1:
        ani.pause()
        # break
    # ax.plot(car_pos[0], car_pos[1], 'ro', markersize=5)
    # obstacles_observed[1] = []
    # Update distance plot
    
    for obs in obstacles:
        label = "障碍物"  if obs[0] == 10 else None
        plt.plot(obs[0], obs[1], 'wo', markersize=15, markeredgecolor='black',label=label)  
    # for j in range(len(frames_target)-1):
    #     label = "无人车位置" if j == 0 else None
    #     ax.plot([frames_car[j][0], frames_car[j+1][0]], [frames_car[j][1], frames_car[j+1][1]], color='black', alpha=0.5,linewidth=1.5,label = label)
    #     i = j
    #     label1 = "目标位置" if i == 0 else None
    #     ax.plot([frames_target[i][0], frames_target[i + 1][0]], [frames_target[i][1], frames_target[i + 1][1]], color='green', alpha=0.5,linewidth=2.5,label = label1)
    ax.plot(car_pos[0], car_pos[1], 'ko', markersize=3)
    ax.plot(target_pos[0], target_pos[1], 'go', markersize=5)
    # # ax.set_title(f"巡逻与追踪任务切换 t={frame}")
    # print(frame)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 30)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('X坐标')
    ax.set_ylabel('Y坐标')
    # plt.legend()
    # plt.savefig('D:\新文件夹\毕业设计\巡逻转跟踪3.png', dpi=400)
ani = FuncAnimation(fig, update, frames=np.arange(0, 200, 1), interval=50)
plt.show()
# Create animation

# car_pos = np.array([path[0][0], path[0][1]])
# for i in range(len(path) - 1):
#     plt.plot([path[i][0], path[i + 1][0]], [path[i][1], path[i + 1][1]], color='green')  
#     car_pos = np.array([path[i+1][0], path[i+1][1]])
#     plt.plot(car_pos[0], car_pos[1], 'ro', markersize=3)
# plt.imshow(grid_map.T, cmap="gray", vmin=0, vmax=1)
# plt.show()



# for obs in obstacles:
#     label = "障碍物"  if obs[0] == 10 else None
#     plt.plot(obs[0], obs[1], 'wo', markersize=15, markeredgecolor='black',label=label)  
# for j in range(len(frames_target)-1):
#     label = "无人车位置" if j == 0 else None
#     ax.plot([frames_car[j][0], frames_car[j+1][0]], [frames_car[j][1], frames_car[j+1][1]], color='black', alpha=0.5,linewidth=1.5,label = label)
#     i = j
#     label1 = "目标位置" if i == 0 else None
#     ax.plot([frames_target[i][0], frames_target[i + 1][0]], [frames_target[i][1], frames_target[i + 1][1]], color='green', alpha=0.5,linewidth=2.5,label = label1)
# ax.plot(car_pos[0], car_pos[1], 'ko', markersize=3)
# ax.plot(target_pos[0], target_pos[1], 'go', markersize=5)
# ax.set_title(f"目标动态追踪 t={frame}")
# ax.set_xlim(0, 30)
# ax.set_ylim(0, 30)
# ax.set_aspect('equal', adjustable='box')
# ax.set_xlabel('X坐标')
# ax.set_ylabel('Y坐标')
# plt.legend()
# plt.show()