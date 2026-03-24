import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import kalman_filter as Kalman
import path_fitting as pfit
import route_planning as rtplan
import path_fitting as ptfit
import time
#使用路径成本cost作为错误码：
# cost = 1000 #路径规划超限（路径过长）或没有路径
# cost = 999  #返回路径为空，或没检测到目标
# cost = 998  #没有探测到目标，且目标位置存储也为空
# cost = 997  #使用存储的路径接近目标
# a = [(4, 15), (5, 16), (6, 16), (7, 16), (8, 16), (9, 16), (10, 17), (10, 18), (10, 19), (11, 20), (12, 20), (13, 20), (14, 20), (15, 21), (15, 22), (15, 23), (15, 24), (16, 25), (17, 25), (18, 25), (19, 25), (20, 25), (21, 25), (22, 25), (23, 25), (24, 24), (24, 23), (24, 22), (24, 21), (25, 20), (25, 19), (25, 18), (24, 17), (24, 16)]
# fited_path, num_points_on_curve = ptfit.fit_all_path(a)
def target_motion(t):
    # 这里是一个例子：x 方向的多项式运动模型
    tx = 10+t/60#8*np.sin(0.1*t)
    # 生成一个多项式运动模型的 y 方向数据
    ty = 20-2*t/30#+6*np.cos(0.1*t)
    return np.array([tx, ty])
# 生成高斯分布随机数的函数
def gaussian_distribution_generator(var):
    return np.random.normal(loc=0.0, scale=var)
def estimate_target(target_pos,mem_target):#,ax
    estimated_position = target_pos
    if any(mem_target):
        true_pos = [(mem_target[0],mem_target[1]),(target_pos[0], target_pos[1])]
        estimated_position = Kalman.pos_predict(true_pos)
        # ax.plot(estimated_position[-1][0],estimated_position[-1][1], 'bo', markersize=5)
        estimated_position = (estimated_position[-1][0],estimated_position[-1][1])
    mem_target=target_pos
    target_pos = (int(target_pos[0]),int(target_pos[1]))
    estimated_position = (int(estimated_position[0]),int(estimated_position[1]))
    return estimated_position,mem_target

def sense_field(car_pos_any,radar_line_points,obstacle_coords,obstacles_observed,target_pos,ax,angle,epsilon = 0.6, map_size = (100, 100)):#
    target_detected = False
    obstacle_detected = False
    for point in radar_line_points:
        point_int = tuple(point.astype(float))
        if not (0 <= point_int[0] < map_size[0] and 0 <= point_int[1] < map_size[1]):
            continue
        for obstacle in obstacle_coords:
            if np.linalg.norm(point - obstacle) <= epsilon:
                ax.plot([car_pos_any[0], point[0]], [car_pos_any[1], point[1]], color='yellow',linewidth = 0.5)
                obstacles_observed.append(tuple(obstacle))
                obstacle_detected = True
                break
        if obstacle_detected:
            break
        if np.linalg.norm(point - target_pos) <= 1:
            target_detected = True
            break
        # label = "模拟雷达范围" if all(point == radar_line_points[0]) and angle < 0.5 and angle >0 else None 
        # ax.plot(point[0], point[1], 'go', markersize=1,label = label)

        # ax.plot(point[0], point[1], 'ro', markersize=3) 
        # ax.plot(point[0], point[1], 'go', markersize=1)
    return obstacles_observed,target_detected
def car_sense_procedure(car_pos_any,target_pos,obstacle_coords,angle_linspace,radar_range,num_radar_samples,ax):#
    obstacles_observed = []
    target_detected = False
    for angle in angle_linspace:
        target_detected_in_angle = False
        ray_angle = angle
        ray_direction = np.array([np.cos(ray_angle), np.sin(ray_angle)])
        radar_line_points_1 = ray_direction * np.linspace(0, radar_range, num=num_radar_samples)[:, np.newaxis] + car_pos_any 
        obstacles_observed,target_detected_in_angle = sense_field(car_pos_any,radar_line_points_1,obstacle_coords,obstacles_observed,target_pos,ax,angle)#
        if target_detected_in_angle:
            target_detected = True
    obstacles_observed = set(obstacles_observed)
    return obstacles_observed , target_detected
velocity = 4
def motive_follow(car_pos_any,estimated_position,obstacles_observed,infMap,memory_path,ax,iter):#
    int_car_pos_any = np.array(np.round(car_pos_any).astype(int))
    path,cost = rtplan.a_star_algorithm(int_car_pos_any, estimated_position, obstacles_observed, infMap)
    fited_path = []
    if not path ==[]:
        path[0] = (path[0][0],path[0][1])
        try:
            fited_path, num_points_on_curve = pfit.fit_all_path(path)
        except:
            fited_path = []
    # for i in range(len(fited_path) - 1):
    #     ax.plot([fited_path[i][0], fited_path[i + 1][0]], [fited_path[i][1], fited_path[i + 1][1]], color='green',linewidth=1)         
    if not fited_path==[]:
        car_pos_any,iter = pfit.track_fit_path(car_pos_any,fited_path,num_points_on_curve,0,velocity)
        # if len(fited_path)>=velocity:
        #     car_pos_any = np.array([fited_path[velocity-1][0], fited_path[velocity-1][1]])
        # else:
        #     car_pos_any = np.array([fited_path[-1][0], fited_path[-1][1]])
        memory_path = fited_path
        return car_pos_any,cost,memory_path,iter
    else:
        if not memory_path==[]:
            car_pos_any,iter = pfit.track_fit_path(car_pos_any,memory_path,len(memory_path),iter,velocity)
            # if len(memory_path)>=velocity:
            #     car_pos_any = np.array([memory_path[velocity-1][0], memory_path[velocity-1][1]])
            #     memory_path = memory_path[velocity-1:]
            # else:
            #     # print("a car is approching target")
            #     car_pos_any = np.array([memory_path[-1][0], memory_path[-1][1]])
            cost = 997
    return car_pos_any,cost,memory_path,iter

def UGV_swarm_follow(car_pos_any,target_pos,mem_target,obstacle_coords,angles,radar_range,num_radar_samples,infMap,memory_path,ax,iter):#
    obstacles_observed , target_detected =car_sense_procedure(car_pos_any,target_pos,obstacle_coords,angles,radar_range,num_radar_samples,ax)#
    if target_detected:
        ax.plot([car_pos_any[0],target_pos[0]], [car_pos_any[1],target_pos[1]], color='yellow',linewidth = 0.5,label = "探测到物体")
        observed_target_pos = target_pos
        # estimated_position,mem_target = estimate_target(observed_target_pos,mem_target)#,ax
        try:
            estimated_position,mem_target = estimate_target(observed_target_pos,mem_target)#,a
        except:
            estimated_position = mem_target
        car_pos_any,cost,memory_path,iter= motive_follow(car_pos_any,estimated_position,obstacles_observed,infMap,memory_path,ax,iter)#
    else:
        if any(mem_target):
            estimated_position = mem_target
            car_pos_any,cost,memory_path,iter= motive_follow(car_pos_any,estimated_position,obstacles_observed,infMap,memory_path,ax,iter)#
        else:
            cost = 998
    # print(car_pos_any,'detect',target_detected)
    #第i辆车
    # car_pos_any,cost,memory_path= motive_follow(car_pos_any,observed_target_pos,radar_range,estimated_position,obstacles_observed,infMap,memory_path,ax)#
    obstacles_observed = []
    if target_detected:
        broadcast_target_pos = estimated_position
    else:
        broadcast_target_pos = []
    return car_pos_any,cost,memory_path,mem_target,broadcast_target_pos,iter
def UGV_distant_follow(car_pos_any,target_pos,mem_target,obstacle_coords,angles,radar_range,num_radar_samples,infMap,memory_path,ax,iter):#
    obstacles_observed , target_detected = car_sense_procedure(car_pos_any,target_pos,obstacle_coords,angles,radar_range,num_radar_samples,ax)#
    observed_target_pos = target_pos
    estimated_position,mem_target = estimate_target(observed_target_pos,mem_target)#,ax
    car_pos_any,cost,memory_path,iter= motive_follow(car_pos_any,estimated_position,obstacles_observed,infMap,memory_path,ax,iter)#
    broadcast_target_pos = []
    return car_pos_any,cost,memory_path,mem_target,broadcast_target_pos,iter

# # Define parameters
# map_size = (30, 30)  # Map size (arbitrary units, assume meters)
# car_pos = np.array([[25, 25],[8, 25],[25, 10],[8, 10]],np.float64)
# target_pos = target_motion(14)  # Initial target position
# radar_range = 12  # Maximum radar detection range
# radar_angle = np.radians(360)  # Radar field of view angle
# epsilon = 0.6  # Distance threshold to consider obstacle
# obs_Inf_range = 10
# num_radar_samples = 15  # Number of radar samples
# obstacles = [(10, 10), (15, 20),(20,20), (25, 20),(12,24),(25,23),(14,15),(16,13)]  # Example obstacle positions
# obstacle_coords = [np.array(obstacle) for obstacle in obstacles]
# infMap = rtplan.influence_Map(obstacles,obs_Inf_range)
# angle_min = -radar_angle / 2
# angle_max = radar_angle / 2
# angles = np.linspace(angle_min, angle_max, num=num_radar_samples+1)
# mem_target = [[],[],[],[]]
# memory_path = [[],[],[],[]]
# frames_car = [[],[],[],[]]
# frames_target = []
# iter = [[],[],[],[]]
# broadcast_target_pos = []
# frames_dist = []
# fig,(ax,ax1) = plt.subplots(2,1,figsize = (6,8),gridspec_kw={'height_ratios': [3, 1]})
# fig.subplots_adjust(hspace=0.2)
# # ax.set_title("2D Simulation Environment with Car and Radar Obstacle Avoidance")
# ax.set_xlim(0, map_size[0])
# ax.set_ylim(0, map_size[1])
# ax.set_aspect('equal', adjustable='box')
# ax.set_xlabel('X-axis')
# ax.set_ylabel('Y-axis')

# def update(frame):
# # for frame in range(45):
#     global car_pos,target_pos,mem_target,broadcast_target_pos,iter
#     target_pos = target_motion(frame)
#     ax.cla()
#     ax.plot(target_pos[0], target_pos[1], 'go', markersize=5,label = "目标位置")
#     for i in range(1):
#         ax.plot(car_pos[i][0], car_pos[i][1], 'ko', markersize=6,label = "无人车")
#         car_pos[i],cost,memory_path[i],mem_target[i],applying_broadcast_targetpos,iter[i] = UGV_swarm_follow(car_pos[i],target_pos,mem_target[i],obstacle_coords,angles,radar_range,num_radar_samples,infMap,memory_path[i],ax,iter[i])
#         # print(f"the car {i} route cost {cost}")
#         if cost == 998 and not broadcast_target_pos == []:
#             mem_target[i] = broadcast_target_pos
#             # print(f"the car {i} is using broadcast pos {broadcast_target_pos}")
#             car_pos[i],cost,memory_path[i],mem_target[i],applying_broadcast_targetpos,iter[i] = UGV_distant_follow(car_pos[i],target_pos,mem_target[i],obstacle_coords,angles,radar_range,num_radar_samples,infMap,memory_path[i],ax,iter[i])
#         if not applying_broadcast_targetpos ==[]:
#             # print(f"the car {i} apply for broadcast {applying_broadcast_targetpos}")
#             broadcast_target_pos = applying_broadcast_targetpos
#         # Update distance plot
#         frames_car[i].append(car_pos[i])
#     frames_target.append(target_pos)
#     frames_dist.append(np.sqrt((car_pos[0][0]-target_pos[0])**2+(car_pos[0][1]-target_pos[1])**2))
#     for obs in obstacle_coords:
#         label = "障碍物"  if obs[0] == 10 else None
#         ax.plot(obs[0], obs[1], 'wo', markersize=15, markeredgecolor='black',label = label)
#     # ax.set_title("无人车感知模型示意图")
#     ax.set_xlim(0, map_size[0])
#     ax.set_ylim(0, map_size[1])
#     ax.set_aspect('equal', adjustable='box')
#     ax.set_xlabel('X坐标')
#     ax.set_ylabel('Y坐标')
#     # try:
#     #     t = [i for i in range(-10,0)]
#     #     ax1.plot(t,frames_dist[-10:0])
#     # except:
#     ax1.cla()
#     try:
#         t = [i for i in range(-10,0)]
#         ax1.plot(t,frames_dist[-10:0])
#     except:
#         t = [i-len(frames_dist) for i in range(len(frames_dist))]
#         ax1.plot(t,frames_dist)
#     # ax1.set_aspect('equal', adjustable='box')
#     ax1.set_ylim(0,15)
#     ax1.set_xlabel('时间')
#     ax1.set_ylabel('目标距离')
# #     # Redraw the plot
# # # Create animation
# ani = FuncAnimation(fig, update, frames=np.arange(100, 200, 1), interval=50)
# # ax.legend()
# # plt.savefig('D:\新文件夹\毕业设计\无人车感知范围.png', dpi=400)
# plt.show()